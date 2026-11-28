//! `context-compiler-ir`: Pure, zero-I/O multi-level Context Compiler IR
//! (`L0 -> IFC -> L1 -> L2 -> L3`) with invertible wire envelope verification.

pub mod ifc;
pub mod l0;
pub mod l1;
pub mod l2;
pub mod l3;

use l0::L0ContextInput;
use l1::{compile_l0_to_l1, CompileError, MeasureOracle};
use l2::{compile_l1_to_l2, L2Layout};
use l3::{compile_l2_to_l3, L3Error, L3WireArtifact};
use std::fmt;

/// Unified error type for end-to-end compilation helpers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompilePipelineError {
    Compile(CompileError),
    Lower(L3Error),
}

impl fmt::Display for CompilePipelineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Compile(e) => write!(f, "{e}"),
            Self::Lower(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for CompilePipelineError {}

impl From<CompileError> for CompilePipelineError {
    fn from(value: CompileError) -> Self {
        Self::Compile(value)
    }
}

impl From<L3Error> for CompilePipelineError {
    fn from(value: L3Error) -> Self {
        Self::Lower(value)
    }
}

/// Compiles `L0ContextInput` through `IFC -> L1 -> L2`.
pub fn compile_to_l2(
    input: &L0ContextInput,
    oracle: &dyn MeasureOracle,
) -> Result<L2Layout, CompilePipelineError> {
    let l1 = compile_l0_to_l1(input, oracle)?;
    let l2 = compile_l1_to_l2(&l1)?;
    Ok(l2)
}

/// Compiles `L0ContextInput` end-to-end through `IFC -> L1 -> L2 -> L3`.
pub fn compile_to_l3(
    input: &L0ContextInput,
    oracle: &dyn MeasureOracle,
) -> Result<L3WireArtifact, CompilePipelineError> {
    let l2 = compile_to_l2(input, oracle)?;
    let l3 = compile_l2_to_l3(&l2)?;
    Ok(l3)
}
