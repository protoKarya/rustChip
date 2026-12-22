//! FFI to the Akida 2.19.1 host library that programs `/dev/akida0`.

#![allow(unsafe_code)]

use crate::error::{AkidaError, Result};
use std::os::raw::{c_char, c_int};

unsafe extern "C" {
    fn akida_k_ensure_device(err: *mut c_char, err_len: usize) -> c_int;
    fn akida_k_load(
        fb: *const u8,
        fb_len: usize,
        in_elems: *mut u32,
        out_elems: *mut u32,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
    fn akida_k_infer(
        input: *const u8,
        input_len: usize,
        output: *mut f32,
        output_len: usize,
        written: *mut usize,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
    fn akida_k_inference_clk() -> u32;
    fn akida_k_unload();
}

fn take_err(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

pub fn ensure_device() -> Result<()> {
    let mut err = [0u8; 512];
    let rc = unsafe { akida_k_ensure_device(err.as_mut_ptr().cast(), err.len()) };
    if rc != 0 {
        return Err(AkidaError::hardware_error(take_err(&err)));
    }
    Ok(())
}

pub fn load_flatbuffer(fb: &[u8]) -> Result<(u32, u32)> {
    let mut err = [0u8; 512];
    let mut in_elems = 0u32;
    let mut out_elems = 0u32;
    let rc = unsafe {
        akida_k_load(
            fb.as_ptr(),
            fb.len(),
            &mut in_elems,
            &mut out_elems,
            err.as_mut_ptr().cast(),
            err.len(),
        )
    };
    if rc != 0 {
        return Err(AkidaError::hardware_error(format!(
            "KernelBackend could not program the device: {}",
            take_err(&err)
        )));
    }
    Ok((in_elems, out_elems))
}

pub fn infer_u8(input: &[u8], output_len: usize) -> Result<(Vec<f32>, u32)> {
    let mut err = [0u8; 512];
    let mut output = vec![0.0f32; output_len];
    let mut written = 0usize;
    let rc = unsafe {
        akida_k_infer(
            input.as_ptr(),
            input.len(),
            output.as_mut_ptr(),
            output.len(),
            &mut written,
            err.as_mut_ptr().cast(),
            err.len(),
        )
    };
    if rc != 0 {
        return Err(AkidaError::hardware_error(take_err(&err)));
    }
    output.truncate(written);
    let clk = unsafe { akida_k_inference_clk() };
    Ok((output, clk))
}

pub fn unload() {
    unsafe { akida_k_unload() }
}
