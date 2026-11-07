//! CopulaGAN: CTGAN on columns first normalized through their own learned distributions.
//! The docs label this model experimental.

use serde::{Deserialize, Serialize};
use synthroute_core::{Job, Result};

use crate::processor::{Encoded, EncodedCondition, EncodedKind};
use crate::single::config::CopulaGanConfig;
use crate::single::ctgan::CtganModel;
use crate::transforms::GaussianNormalizer;

/// A fitted CopulaGAN.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CopulaGanModel {
    /// One per column, for the continuous ones.
    normalizers: Vec<Option<GaussianNormalizer>>,
    model: CtganModel,
}

impl CopulaGanModel {
    pub fn fit(encoded: &Encoded, config: &CopulaGanConfig, seed: u64, job: &Job) -> Result<Self> {
        job.check()?;
        job.stage("Learning column distributions");
        let mut normalized = encoded.clone();
        let mut normalizers = Vec::with_capacity(encoded.columns.len());
        for column in &mut normalized.columns {
            if column.kind != EncodedKind::Continuous {
                normalizers.push(None);
                continue;
            }
            let kind = config
                .numerical_distributions
                .get(&column.name)
                .copied()
                .unwrap_or(config.default_distribution);
            let normalizer = GaussianNormalizer::fit(kind, &column.values);
            column
                .values
                .iter_mut()
                .for_each(|value| *value = normalizer.forward(*value));
            normalizers.push(Some(normalizer));
        }
        Ok(Self {
            normalizers,
            model: CtganModel::fit(&normalized, &config.ctgan, seed, job)?,
        })
    }

    pub fn inner(&self) -> &CtganModel {
        &self.model
    }

    pub fn sample(
        &self,
        rows: usize,
        conditions: &[(String, EncodedCondition)],
        seed: u64,
        job: &Job,
    ) -> Result<Encoded> {
        let mut encoded = self.model.sample(rows, conditions, seed, job)?;
        for (column, normalizer) in encoded.columns.iter_mut().zip(&self.normalizers) {
            if let Some(normalizer) = normalizer {
                column
                    .values
                    .iter_mut()
                    .for_each(|value| *value = normalizer.reverse(*value));
            }
        }
        Ok(encoded)
    }
}
