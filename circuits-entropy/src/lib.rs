//! Entropy-coding circuits of a zero-knowledge proof for baseline JPEG, written in the Flock
//! Boolean DSL.
//!
//! Three domains are linked by two selector-gated tuple channels:
//! - [`token`]: one instance per MCU; encodes the committed coefficients and sends
//!   `(end offset, 27-bit window)` per emitted token on the token channel;
//! - [`stream`]: one instance per 128-bit word of the destuffed stream; offers
//!   `(end position, preceding 27 bits)` for every bit position, receives its bytes on the
//!   byte channel; plus the tail gadget for the final-byte padding;
//! - [`stuffing`]: one instance per 64 hashed file bytes; removes stuffed zeros and sends
//!   `(destuffed index, byte)` on the byte channel.
//!
//! [`witness`] fills all inputs from a JPEG file parsed by `jpeg-ref`; [`harness`] evaluates
//! every instance, checks every row, the copy constraints and boundary values, and both
//! multiset equalities.

pub mod compact;
pub mod eval;
pub mod harness;
pub mod stream;
pub mod stuffing;
pub mod tables;
pub mod token;
pub mod witness;
