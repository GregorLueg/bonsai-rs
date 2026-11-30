//! Sanity on the GPU, when this build and this machine can reach one.
//!
//! The `gpu` feature is fixed at build time; whether wgpu finds an adapter is
//! only known at runtime. [`gpu_available`] answers both, and asking for the GPU
//! where it is `False` raises rather than falling back silently. The device path
//! is `f32` throughout, since wgpu has no `f64`.

use pyo3::prelude::*;
use sanity_sc_rs::config::SanityParams;
use sanity_sc_rs::float::SanityFloat;
use sanity_sc_rs::input::CountMatrix;
use sanity_sc_rs::{GeneView, SanityOutput};

use crate::error::{BErr, BonsaiError};

////////////
// Probe  //
////////////

/// Try to stand up a wgpu client on the default device.
///
/// Acquiring a client panics when there is no adapter, so the attempt is caught
/// (the release profile pins `panic = "unwind"`) with the panic hook silenced.
///
/// ### Returns
///
/// `true` if a client came back, `false` if the attempt panicked.
#[cfg(feature = "gpu")]
fn probe() -> bool {
    use cubecl::wgpu::WgpuDevice;

    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let ok = std::panic::catch_unwind(|| {
        let _ = cubecl::Device::from(WgpuDevice::default()).client();
    })
    .is_ok();
    std::panic::set_hook(hook);
    ok
}

/// Stub for builds without the `gpu` feature.
///
/// ### Returns
///
/// Always `false`.
#[cfg(not(feature = "gpu"))]
fn probe() -> bool {
    false
}

/// Whether Sanity can run on the GPU here.
///
/// ### Params
///
/// * `py` - Attached interpreter token
///
/// ### Returns
///
/// `True` only when this build has the `gpu` feature **and** wgpu resolves an
/// adapter. Safe to call on any machine.
#[pyfunction]
pub fn gpu_available(py: Python<'_>) -> bool {
    py.detach(probe)
}

/// Refuse a GPU request this build or machine cannot serve.
///
/// Call with the interpreter attached, before detaching, so the refusal is a Python exception.
///
/// ### Params
///
/// * `gpu` - Whether the caller asked for the GPU
///
/// ### Returns
///
/// `Ok` when the request can be served, or a `BonsaiError` saying why not.
pub(crate) fn check(gpu: bool) -> PyResult<()> {
    if !gpu || probe() {
        return Ok(());
    }
    let why = if cfg!(feature = "gpu") {
        "gpu=True, but wgpu found no adapter on this machine"
    } else {
        "gpu=True, but this build of bonsai-rs has no GPU support compiled in"
    };
    Err(BonsaiError::new_err(format!(
        "{why}; check bonsai_rs.gpu_available() first"
    )))
}

////////////
// Sanity //
////////////

/// Run Sanity on the device the caller chose.
///
/// ### Params
///
/// * `counts` - The counts
/// * `totals` - Total UMIs per cell over all genes
/// * `sp` - Sanity parameters
/// * `gpu` - Run on the GPU; [`check`] must have passed for it
///
/// ### Returns
///
/// The Sanity output, or the error either path raised.
pub(crate) fn run_sanity<T: SanityFloat>(
    counts: &CountMatrix,
    totals: &[f64],
    sp: SanityParams,
    gpu: bool,
) -> Result<SanityOutput<T>, BErr> {
    #[cfg(feature = "gpu")]
    if gpu {
        use cubecl::wgpu::WgpuDevice;

        let client = cubecl::Device::from(WgpuDevice::default()).client();
        return Ok(sanity_sc_rs::gpu::sanity_gpu::<T>(
            counts,
            totals,
            Some(sp),
            &client,
        )?);
    }
    let _ = gpu;
    Ok(sanity_sc_rs::sanity::<T>(counts, totals, Some(sp))?)
}

/// [`run_sanity`], storing only the genes `keep` accepts.
///
/// On the GPU the predicate sees the device's `f32` rows widened to `f64`, so
/// a gene sitting on a threshold can go the other way from the CPU run.
///
/// ### Params
///
/// * `counts` - The counts
/// * `totals` - Total UMIs per cell over all genes
/// * `sp` - Sanity parameters
/// * `gpu` - Run on the GPU; [`check`] must have passed for it
/// * `keep` - Returns `true` for a gene to store
///
/// ### Returns
///
/// The kept genes, with their rows of `counts` in `genes`, or the error
/// either path raised.
pub(crate) fn run_sanity_select<T, F>(
    counts: &CountMatrix,
    totals: &[f64],
    sp: SanityParams,
    gpu: bool,
    keep: F,
) -> Result<SanityOutput<T>, BErr>
where
    T: SanityFloat,
    F: Fn(GeneView<'_>) -> bool + Sync,
{
    #[cfg(feature = "gpu")]
    if gpu {
        use cubecl::wgpu::WgpuDevice;

        let client = cubecl::Device::from(WgpuDevice::default()).client();
        return Ok(sanity_sc_rs::gpu::sanity_gpu_select::<T, F>(
            counts,
            totals,
            Some(sp),
            &client,
            keep,
        )?);
    }
    let _ = gpu;
    Ok(sanity_sc_rs::sanity_select::<T, F>(
        counts,
        totals,
        Some(sp),
        keep,
    )?)
}
