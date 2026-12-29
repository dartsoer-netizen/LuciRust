//! The C interface of libluci (luci/c_api/luci.h) and the safe types on it. All
//! `unsafe` of the program is here.

use std::ffi::{CStr, CString, c_char};
use std::marker::PhantomData;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::ptr::{self, NonNull};

use crate::error::Error;

/// The opaque luci_engine.
#[repr(C)]
struct EngineHandle {
    _private: [u8; 0],
}

/// The opaque luci_conversation.
#[repr(C)]
struct ConversationHandle {
    _private: [u8; 0],
}

/// The opaque luci_error.
#[repr(C)]
struct ErrorHandle {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn luci_error_message(error: *const ErrorHandle) -> *const c_char;
    fn luci_error_free(error: *mut ErrorHandle);
    fn luci_engine_open(
        model_path: *const c_char,
        max_ctx: i32,
        max_chunk: i32,
        device: i32,
        engine: *mut *mut EngineHandle,
    ) -> *mut ErrorHandle;
    fn luci_engine_free(engine: *mut EngineHandle);
    fn luci_conversation_start(
        engine: *mut EngineHandle,
        conversation: *mut *mut ConversationHandle,
    ) -> *mut ErrorHandle;
    fn luci_conversation_prefill(
        conversation: *mut ConversationHandle,
        tokens: *const i32,
        count: usize,
        next: *mut i32,
    ) -> *mut ErrorHandle;
    fn luci_conversation_decode(
        conversation: *mut ConversationHandle,
        token: i32,
        next: *mut i32,
    ) -> *mut ErrorHandle;
    fn luci_conversation_position(
        conversation: *const ConversationHandle,
        position: *mut i64,
    ) -> *mut ErrorHandle;
    fn luci_conversation_free(conversation: *mut ConversationHandle);
}

/// Where the engine computes. The numbers are those of luci.h.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Cpu = 0,
    Gpu = 1,
}

/// An error that a function of libluci returned.
struct ReturnedError {
    handle: NonNull<ErrorHandle>,
}

impl ReturnedError {
    fn message(&self) -> String {
        // SAFETY: the error is alive, and its message is a NUL-terminated
        // string that lives as long as it.
        unsafe { CStr::from_ptr(luci_error_message(self.handle.as_ptr())) }
            .to_string_lossy()
            .into_owned()
    }
}

impl Drop for ReturnedError {
    fn drop(&mut self) {
        // SAFETY: the handle is ours and is not used afterwards.
        unsafe { luci_error_free(self.handle.as_ptr()) };
    }
}

/// Takes over the error that a function of libluci returned, if any.
fn check(error: *mut ErrorHandle) -> Result<(), Error> {
    match NonNull::new(error) {
        None => Ok(()),
        Some(handle) => Err(Error::new(ReturnedError { handle }.message())),
    }
}

/// A loaded model.
pub struct Engine {
    handle: NonNull<EngineHandle>,
}

impl Engine {
    pub fn open(path: &Path, max_ctx: i32, max_chunk: i32, device: Device) -> Result<Self, Error> {
        let path = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| Error::new("the model path holds a NUL byte"))?;
        let mut handle = ptr::null_mut();
        // SAFETY: the path is a NUL-terminated string and `handle` can be written.
        check(unsafe {
            luci_engine_open(
                path.as_ptr(),
                max_ctx,
                max_chunk,
                device as i32,
                &mut handle,
            )
        })?;
        let handle = NonNull::new(handle).ok_or_else(|| Error::new("libluci gave no engine"))?;
        Ok(Engine { handle })
    }

    /// A new conversation. It borrows the engine mutably, so there is one at a
    /// time and the engine outlives it.
    pub fn decoder(&mut self) -> Result<Decoder<'_>, Error> {
        let mut handle = ptr::null_mut();
        // SAFETY: the engine is alive and `handle` can be written.
        check(unsafe { luci_conversation_start(self.handle.as_ptr(), &mut handle) })?;
        let handle =
            NonNull::new(handle).ok_or_else(|| Error::new("libluci gave no conversation"))?;
        Ok(Decoder {
            handle,
            _engine: PhantomData,
        })
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        // SAFETY: the handle is ours, and no Decoder borrows the engine any more.
        unsafe { luci_engine_free(self.handle.as_ptr()) };
    }
}

/// One conversation of an engine.
pub struct Decoder<'engine> {
    handle: NonNull<ConversationHandle>,
    _engine: PhantomData<&'engine mut Engine>,
}

impl Decoder<'_> {
    /// Takes the tokens of a turn and returns the greedy token after the last.
    pub fn prefill(&mut self, tokens: &[i32]) -> Result<i32, Error> {
        let mut next = 0;
        // SAFETY: the conversation is alive, `tokens` holds `len` numbers and
        // `next` can be written.
        check(unsafe {
            luci_conversation_prefill(
                self.handle.as_ptr(),
                tokens.as_ptr(),
                tokens.len(),
                &mut next,
            )
        })?;
        Ok(next)
    }

    /// Takes one token and returns the next greedy one.
    pub fn decode(&mut self, token: i32) -> Result<i32, Error> {
        let mut next = 0;
        // SAFETY: the conversation is alive and `next` can be written.
        check(unsafe { luci_conversation_decode(self.handle.as_ptr(), token, &mut next) })?;
        Ok(next)
    }

    /// The number of tokens taken.
    pub fn position(&self) -> Result<i64, Error> {
        let mut position = 0;
        // SAFETY: the conversation is alive and `position` can be written.
        check(unsafe { luci_conversation_position(self.handle.as_ptr(), &mut position) })?;
        Ok(position)
    }
}

impl Drop for Decoder<'_> {
    fn drop(&mut self) {
        // SAFETY: the handle is ours and its engine is still alive.
        unsafe { luci_conversation_free(self.handle.as_ptr()) };
    }
}
