use std::sync::{Arc, Mutex};

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::Ptx;

use crate::{MatrixError, params::Params};

const MAX_LENGTH: usize = 60;

#[derive(Clone)]
struct Kernels {
    context: Arc<CudaContext>,
    profiles: CudaFunction,
    pairs: CudaFunction,
}

impl Kernels {
    fn shared() -> Result<Self, MatrixError> {
        static KERNELS: Mutex<Option<Kernels>> = Mutex::new(None);
        let mut cache = KERNELS
            .lock()
            .map_err(|_| MatrixError::Runtime("CUDA initialization lock poisoned".into()))?;
        if let Some(kernels) = cache.as_ref() {
            return Ok(kernels.clone());
        }
        let context = super::driver::open_context()?;
        let module = context.load_module(Ptx::from_src(include_str!("approximate.ptx")))?;
        let kernels = Self {
            profiles: module.load_function("strand_profiles")?,
            pairs: module.load_function("pair_energies")?,
            context,
        };
        *cache = Some(kernels.clone());
        Ok(kernels)
    }
}

pub(crate) struct ApproximateFold {
    kernels: Kernels,
    stream: Arc<CudaStream>,
    tables: CudaSlice<i32>,
}

impl ApproximateFold {
    pub(crate) fn new(params: &Params) -> Result<Self, MatrixError> {
        let kernels = Kernels::shared()?;
        let stream = kernels.context.new_stream()?;
        let tables = stream.clone_htod(&params.gpu_tables())?;
        Ok(Self {
            kernels,
            stream,
            tables,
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
        // SAFETY: the first launch writes both complete 61-element profiles for every strand.
        let mut profiles = unsafe { stream.alloc::<i32>(n * 2 * (MAX_LENGTH + 1)) }?;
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
        // SAFETY: arguments follow strand_profiles' ABI. Tokens cover n rows of width columns.
        unsafe { launch.launch(grid(n)) }?;
        let mut launch = stream.launch_builder(&self.kernels.pairs);
        launch
            .arg(&tokens)
            .arg(&self.tables)
            .arg(&profiles)
            .arg(&mut output)
            .arg(&count)
            .arg(&width);
        // SAFETY: arguments follow pair_energies' ABI. Both kernels use this stream, in order.
        unsafe { launch.launch(grid(cells)) }?;
        let result = stream.clone_dtoh(&output)?;
        stream.synchronize()?;
        Ok(result)
    }
}
