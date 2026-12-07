use std::sync::{Arc, Mutex};

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::Ptx;

use crate::{ApproximateOptions, MatrixError, params::Params};

const MAX_LENGTH: usize = 60;

#[derive(Clone)]
struct Kernels {
    context: Arc<CudaContext>,
    profiles: CudaFunction,
    pairs: CudaFunction,
}

impl Kernels {
    fn shared(configured: bool) -> Result<Self, MatrixError> {
        static KERNELS: Mutex<[Option<Kernels>; 2]> = Mutex::new([None, None]);
        let mut cache = KERNELS
            .lock()
            .map_err(|_| MatrixError::Runtime("CUDA initialization lock poisoned".into()))?;
        let cached = &mut cache[usize::from(configured)];
        if let Some(kernels) = cached.as_ref() {
            return Ok(kernels.clone());
        }
        let (ptx, profiles, pairs) = if configured {
            (
                include_str!("approximate_configured.ptx"),
                "strand_profiles_limited",
                "pair_energies_limited",
            )
        } else {
            (
                include_str!("approximate.ptx"),
                "strand_profiles",
                "pair_energies",
            )
        };
        let context = super::driver::open_context()?;
        let module = context.load_module(Ptx::from_src(ptx))?;
        let kernels = Self {
            profiles: module.load_function(profiles)?,
            pairs: module.load_function(pairs)?,
            context,
        };
        *cached = Some(kernels.clone());
        Ok(kernels)
    }
}

pub(crate) struct ApproximateFold {
    kernels: Kernels,
    stream: Arc<CudaStream>,
    tables: CudaSlice<i32>,
    options: ApproximateOptions,
}

impl ApproximateFold {
    pub(crate) fn new(params: &Params, options: ApproximateOptions) -> Result<Self, MatrixError> {
        let kernels = Kernels::shared(options != ApproximateOptions::default())?;
        let stream = kernels.context.new_stream()?;
        let tables = stream.clone_htod(&params.gpu_tables())?;
        Ok(Self {
            kernels,
            stream,
            tables,
            options,
        })
    }

    pub(crate) fn fold(&self, panel: &[String]) -> Result<Vec<f32>, MatrixError> {
        let n = panel.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        // The kernels use signed 32-bit job indices and one CUDA block per ordered pair.
        let cells = n
            .checked_mul(n)
            .filter(|&cells| cells <= i32::MAX as usize)
            .ok_or(MatrixError::InvalidInput(
                "Too many strands for a single approximate CUDA matrix",
            ))?;
        let width = panel.iter().map(String::len).max().unwrap();
        if width > MAX_LENGTH || panel.iter().any(String::is_empty) {
            return Err(MatrixError::InvalidInput(
                "Approximate CUDA strands must contain 1 to 60 bases",
            ));
        }
        let mut tokens = vec![0u8; n * width];
        for (strand, row) in panel.iter().zip(tokens.chunks_exact_mut(width)) {
            for (base, token) in strand.bytes().zip(row) {
                *token = match base {
                    b'A' => 1,
                    b'C' => 2,
                    b'G' => 3,
                    b'T' => 4,
                    _ => {
                        return Err(MatrixError::InvalidInput(
                            "Expected a sequence of A, C, G and T",
                        ));
                    }
                };
            }
        }
        let stream = &self.stream;
        let tokens = stream.clone_htod(&tokens)?;
        // Each strand has two tail profiles. The branch kernel appends the
        // best side-stem cost for intervals in a 60-by-60 window table.
        let mut profile_stride = 2 * (MAX_LENGTH + 1);
        if self.options.max_branches > 0 {
            profile_stride += MAX_LENGTH * MAX_LENGTH;
        }
        // SAFETY: the first launch writes all profile entries used by the second launch.
        let mut profiles = unsafe { stream.alloc::<i32>(n * profile_stride) }?;
        // SAFETY: each block in the second launch writes its own output cell.
        let mut output = unsafe { stream.alloc::<f32>(cells) }?;
        let grid = |blocks: usize| LaunchConfig {
            grid_dim: (blocks as u32, 1, 1),
            block_dim: (64, 1, 1),
            shared_mem_bytes: 0,
        };
        let width = width as i32;
        let count = n as i32;
        let limited = self.options != ApproximateOptions::default();
        let intra_gap = self.options.intra_gap as i32;
        let inter_gap = self.options.inter_gap as i32;
        let max_branches = self.options.max_branches as i32;
        let opposite_gap = self.options.opposite_gap as i32;
        let mut launch = stream.launch_builder(&self.kernels.profiles);
        launch
            .arg(&tokens)
            .arg(&self.tables)
            .arg(&mut profiles)
            .arg(&width);
        if limited {
            launch.arg(&intra_gap).arg(&max_branches);
        }
        // SAFETY: arguments match the selected profile kernel and tokens cover n rows of width columns.
        unsafe { launch.launch(grid(n)) }?;
        let mut launch = stream.launch_builder(&self.kernels.pairs);
        launch
            .arg(&tokens)
            .arg(&self.tables)
            .arg(&profiles)
            .arg(&mut output)
            .arg(&count)
            .arg(&width);
        if limited {
            launch.arg(&inter_gap).arg(&max_branches).arg(&opposite_gap);
        }
        // SAFETY: arguments match the selected pair kernel. Both kernels use this stream in order.
        unsafe { launch.launch(grid(cells)) }?;
        let result = stream.clone_dtoh(&output)?;
        stream.synchronize()?;
        Ok(result)
    }
}
