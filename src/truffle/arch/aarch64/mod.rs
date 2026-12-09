#[cfg(target_endian = "big")]
mod big;
#[cfg(target_endian = "little")]
mod little;

#[cfg(target_endian = "big")]
pub(super) use self::big::{rsearch, search};
#[cfg(target_endian = "little")]
pub(super) use self::little::{rsearch, search};
