use numpy::{
    IntoPyArray, PyArray2, PyArray3,
    ndarray::{Array2, Array3},
};
use pyo3::{
    exceptions::{PyMemoryError, PyRuntimeError, PyValueError},
    prelude::*,
};

use crate::{MatrixCalculator, MatrixError};

struct GroupInput {
    groups: Vec<Vec<String>>,
    width: usize,
}

impl GroupInput {
    fn read(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        let array = value
            .py()
            .import("numpy")?
            .call_method1("asarray", (value,))?;
        let shape: Vec<usize> = array.getattr("shape")?.extract()?;
        let width = match shape.as_slice() {
            [_, width] => *width,
            [0] => 0,
            _ => {
                return Err(PyValueError::new_err(
                    "Expected a 2-D array of sequences (groups, strands)",
                ));
            }
        };
        let array = if array
            .getattr("dtype")?
            .getattr("kind")?
            .extract::<String>()?
            == "S"
        {
            array.call_method1("astype", ("U",))?
        } else {
            array
        };
        Ok(Self {
            groups: array.call_method0("tolist")?.extract()?,
            width,
        })
    }
}

impl From<MatrixError> for PyErr {
    fn from(error: MatrixError) -> Self {
        match error {
            MatrixError::InvalidInput(msg) => PyValueError::new_err(msg),
            MatrixError::Allocation(msg) => PyMemoryError::new_err(msg),
            MatrixError::Runtime(msg) => PyRuntimeError::new_err(msg),
        }
    }
}

#[pyclass]
struct EnergyCalculator {
    inner: MatrixCalculator,
}

#[pymethods]
impl EnergyCalculator {
    #[new]
    #[pyo3(signature = (*, temperature=37.0, min_loop_size=0, model="turner2004", threads=0, backend="cpu"))]
    fn new(
        py: Python<'_>,
        temperature: f64,
        min_loop_size: i64,
        model: &str,
        threads: u16,
        backend: &str,
    ) -> PyResult<Self> {
        if min_loop_size != 0 {
            return Err(PyValueError::new_err(
                "This implementation supports min_loop_size=0",
            ));
        }
        let model = model.parse()?;
        let backend = backend.parse()?;
        let inner = py.detach(|| {
            MatrixCalculator::with_backend(temperature, model, threads.into(), backend)
        })?;
        Ok(Self { inner })
    }

    /// Return an independent row-major float32 matrix of minimum free energies (kcal/mol).
    fn matrix<'py>(
        &mut self,
        py: Python<'py>,
        rows: Vec<String>,
        columns: Vec<String>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let result = py.detach(|| self.inner.matrix(&rows, &columns))?;
        let array = Array2::from_shape_vec(result.shape(), result.into_values())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(array.into_pyarray(py))
    }

    /// Compute matching groups in parallel. Optionally keep only strict row and column diagonal minima.
    #[pyo3(signature = (rows, columns=None, *, diagonal_min_only=false))]
    fn matrices<'py>(
        &mut self,
        py: Python<'py>,
        rows: &Bound<'py, PyAny>,
        columns: Option<&Bound<'py, PyAny>>,
        diagonal_min_only: bool,
    ) -> PyResult<Bound<'py, PyArray3<f32>>> {
        let rows = GroupInput::read(rows)?;
        let partners = columns.map(GroupInput::read).transpose()?;
        let columns = partners.as_ref().unwrap_or(&rows);
        if diagonal_min_only && rows.width != columns.width {
            return Err(PyValueError::new_err(
                "diagonal_min_only requires square matrices",
            ));
        }
        let array = py.detach(|| -> Result<_, MatrixError> {
            let matrices = self
                .inner
                .matrices(&rows.groups, &columns.groups, diagonal_min_only)?;
            let shape = (matrices.len(), rows.width, columns.width);
            let values = matrices.into_iter().flat_map(|m| m.into_values()).collect();
            Array3::from_shape_vec(shape, values)
                .map_err(|error| MatrixError::Allocation(error.to_string()))
        })?;
        Ok(array.into_pyarray(py))
    }
}

/// Build one matrix. Reuse EnergyCalculator to cache pairs across calls.
#[pyfunction]
#[pyo3(signature = (rows, columns, *, temperature=37.0, min_loop_size=0, model="turner2004", threads=0, backend="cpu"))]
#[allow(clippy::too_many_arguments)]
fn energy_matrix<'py>(
    py: Python<'py>,
    rows: Vec<String>,
    columns: Vec<String>,
    temperature: f64,
    min_loop_size: i64,
    model: &str,
    threads: u16,
    backend: &str,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    EnergyCalculator::new(py, temperature, min_loop_size, model, threads, backend)?
        .matrix(py, rows, columns)
}

/// Return a float32 stack of MFE matrices for matching rows and columns of two sequence arrays.
#[pyfunction]
#[pyo3(signature = (rows, columns=None, *, temperature=37.0, min_loop_size=0, model="turner2004", threads=0, backend="cpu", diagonal_min_only=false))]
#[allow(clippy::too_many_arguments)]
fn energy_matrices<'py>(
    py: Python<'py>,
    rows: &Bound<'py, PyAny>,
    columns: Option<&Bound<'py, PyAny>>,
    temperature: f64,
    min_loop_size: i64,
    model: &str,
    threads: u16,
    backend: &str,
    diagonal_min_only: bool,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    EnergyCalculator::new(py, temperature, min_loop_size, model, threads, backend)?.matrices(
        py,
        rows,
        columns,
        diagonal_min_only,
    )
}

#[pymodule]
fn oligomatrix(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("OPENMP_ENABLED", false)?;
    m.add_class::<EnergyCalculator>()?;
    m.add_function(wrap_pyfunction!(energy_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(energy_matrices, m)?)?;
    Ok(())
}
