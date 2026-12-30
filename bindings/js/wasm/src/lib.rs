//! WebAssembly module behind the TypeScript, Go, Java and C# packages. One JSON string goes
//! in and one comes out, so three exported functions are enough and no binding generator is
//! needed. The JavaScript side is `../src/core.ts`.
//!
//! Protocol: the host gets a buffer from [`ctx_ir_alloc`], writes the UTF-8 request into
//! it and calls [`ctx_ir_handle`], which takes the buffer over. The result packs the
//! response's address (high 32 bits) and length (low 32 bits); the host reads it and
//! returns it with [`ctx_ir_free`].

/// Allocates `len` bytes.
#[no_mangle]
pub extern "C" fn ctx_ir_alloc(len: usize) -> *mut u8 {
    Box::into_raw(vec![0u8; len].into_boxed_slice()).cast()
}

/// Frees a buffer.
///
/// # Safety
/// `ptr` and `len` must describe one live buffer from [`ctx_ir_alloc`] or
/// [`ctx_ir_handle`].
#[no_mangle]
pub unsafe extern "C" fn ctx_ir_free(ptr: *mut u8, len: usize) {
    // SAFETY: both functions leak a boxed slice of exactly `len` bytes.
    drop(unsafe { take(ptr, len) });
}

/// Runs the request in a buffer and frees it.
///
/// # Safety
/// `ptr` and `len` must describe one live buffer from [`ctx_ir_alloc`].
#[no_mangle]
pub unsafe extern "C" fn ctx_ir_handle(ptr: *mut u8, len: usize) -> u64 {
    // SAFETY: the caller hands over a buffer from `ctx_ir_alloc`.
    let request = unsafe { take(ptr, len) };
    let response = match std::str::from_utf8(&request) {
        Ok(text) => ctx_ir_bindings_core::handle_enveloped(text),
        Err(e) => {
            let msg = format!("request is not valid UTF-8: {e}");
            let escaped = msg.replace('\\', "\\\\").replace('"', "\\\"");
            format!("{{\"error\":{{\"kind\":\"request\",\"message\":\"{escaped}\"}}}}")
        }
    }
    .into_bytes()
    .into_boxed_slice();
    drop(request);
    let len = response.len() as u64;
    let ptr = Box::into_raw(response).cast::<u8>() as usize as u64;
    (ptr << 32) | len
}

unsafe fn take(ptr: *mut u8, len: usize) -> Box<[u8]> {
    // SAFETY: the caller passes the address and length of a leaked boxed slice.
    unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)) }
}
