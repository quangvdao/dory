//! BN254 arkworks backend integration tests.

#![cfg(feature = "bn254")]

use ark_bn254 as engine;
use dory_pcs::backends::arkworks as backend;
use dory_pcs::backends::arkworks::BN254 as Curve;

mod arkworks;
