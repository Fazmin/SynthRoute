//! Tables, metadata, jobs and seeded randomness: the foundation of SynthRoute.

pub mod detect;
pub mod error;
pub mod job;
pub mod metadata;
pub mod pii_radar;
pub mod rng;
pub mod table;

pub use error::{Result, SynthError};
pub use job::{Job, JobEvent};
pub use metadata::{ColumnMeta, ColumnRelationship, Metadata, Relationship, Sdtype, TableMeta};
pub use rng::SynthRng;
pub use table::{Column, ColumnData, Dataset, Table, Value};
