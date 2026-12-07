use std::sync::{Arc, Mutex};

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::Ptx;

use crate::{ApproximateOptions, MatrixError, params::Params};

const MAX_LENGTH: usize = 60;

#[derive(Clone, Copy)]
enum Program {
    FixedFour,
    FixedSix,
    Configured {
        intra_gap: i32,
        inter_gap: i32,
        max_branches: i32,
        opposite_gap: i32,
    },
}

impl From<ApproximateOptions> for Program {
    fn from(options: ApproximateOptions) -> Self {
        match (
            options.intra_gap,
            options.inter_gap,
            options.max_branches,
            options.opposite_gap,
        ) {
            (4, 4, 0, 0) => Self::FixedFour,
            (6, 6, 0, 0) => Self::FixedSix,
            (intra, inter, branches, opposite) => Self::Configured {
                intra_gap: intra as i32,
                inter_gap: inter as i32,
                max_branches: branches as i32,
                opposite_gap: opposite as i32,
            },
        }
    }
}

#[derive(Clone)]
struct Kernels {
    context: Arc<CudaContext>,
    profiles: CudaFunction,
    pairs: CudaFunction,
}

impl Kernels {
    fn shared(program: Program) -> Result<Self, MatrixError> {
        static KERNELS: Mutex<[Option<Kernels>; 3]> = Mutex::new([None, None, None]);
        let (slot, ptx, profiles, pairs) = match program {
            Program::FixedSix => (
                0,
                include_str!("approximate.ptx"),
                "strand_profiles",
                "pair_energies",
            ),
            Program::FixedFour => (
                1,
                include_str!("approximate_u4.ptx"),
                "strand_profiles",
                "pair_energies",
            ),
            Program::Configured { .. } => (
                2,
                include_str!("approximate_configured.ptx"),
                "strand_profiles_limited",
                "pair_energies_limited",
            ),
        };
        let mut cache = KERNELS
            .lock()
            .map_err(|_| MatrixError::Runtime("CUDA initialization lock poisoned".into()))?;
        let cached = &mut cache[slot];
        if let Some(kernels) = cached.as_ref() {
            return Ok(kernels.clone());
        }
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
    program: Program,
}

impl ApproximateFold {
    pub(crate) fn new(params: &Params, options: ApproximateOptions) -> Result<Self, MatrixError> {
        let program = Program::from(options);
        let kernels = Kernels::shared(program)?;
        let stream = kernels.context.new_stream()?;
        let tables = stream.clone_htod(&params.gpu_tables())?;
        Ok(Self {
            kernels,
            stream,
            tables,
            program,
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
        if matches!(
            self.program,
            Program::Configured {
                max_branches: 1..,
                ..
            }
        ) {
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
        let mut launch = stream.launch_builder(&self.kernels.profiles);
        launch
            .arg(&tokens)
            .arg(&self.tables)
            .arg(&mut profiles)
            .arg(&width);
        if let Program::Configured {
            intra_gap,
            max_branches,
            ..
        } = &self.program
        {
            launch.arg(intra_gap).arg(max_branches);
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
        if let Program::Configured {
            inter_gap,
            max_branches,
            opposite_gap,
            ..
        } = &self.program
        {
            launch.arg(inter_gap).arg(max_branches).arg(opposite_gap);
        }
        // SAFETY: arguments match the selected pair kernel. Both kernels use this stream in order.
        unsafe { launch.launch(grid(cells)) }?;
        let result = stream.clone_dtoh(&output)?;
        stream.synchronize()?;
        Ok(result)
    }
}
