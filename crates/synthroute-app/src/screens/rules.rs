//! Business rules: found in the data or added by hand. Nothing applies until ticked.

use egui::{RichText, Ui};
use synthroute::{CompareOp, Constraint};

use crate::app::SynthRouteApp;
use crate::state::Screen;
use crate::theme::Palette;
use crate::widgets::{empty_state, labeled, muted, primary_button, screen_header, section};

/// The kinds of rule that can be added by hand.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RuleKind {
    #[default]
    Inequality,
    Range,
    FixedCombinations,
    FixedIncrements,
    OneHot,
    Compare,
}

impl RuleKind {
    const ALL: [RuleKind; 6] = [
        RuleKind::Inequality,
        RuleKind::Range,
        RuleKind::FixedCombinations,
        RuleKind::FixedIncrements,
        RuleKind::OneHot,
        RuleKind::Compare,
    ];

    fn label(self) -> &'static str {
        match self {
            RuleKind::Inequality => "One column is never above another",
            RuleKind::Range => "One column lies between two others",
            RuleKind::FixedCombinations => "Only real combinations may appear",
            RuleKind::FixedIncrements => "Values are multiples of a step",
            RuleKind::OneHot => "Exactly one column is set in each row",
            RuleKind::Compare => "A column compared with a number",
        }
    }
}

/// A rule being written on the Rules screen.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DraftRule {
    pub kind: RuleKind,
    pub first: String,
    pub second: String,
    pub third: String,
    pub strict: bool,
    pub group: Vec<String>,
    pub number: String,
    pub op_index: usize,
}

impl DraftRule {
    /// The rule this draft describes, or why it isn't ready.
    pub fn build(&self) -> Result<Constraint, String> {
        let need = |value: &str, what: &str| {
            if value.is_empty() {
                Err(format!("Choose {what}."))
            } else {
                Ok(value.to_string())
            }
        };
        let number = || {
            self.number
                .trim()
                .parse::<f64>()
                .ok()
                .filter(|value| value.is_finite())
                .ok_or_else(|| "Enter a number.".to_string())
        };
        match self.kind {
            RuleKind::Inequality => Ok(Constraint::Inequality {
                low: need(&self.first, "the lower column")?,
                high: need(&self.second, "the higher column")?,
                strict: self.strict,
            }),
            RuleKind::Range => Ok(Constraint::Range {
                low: need(&self.first, "the lowest column")?,
                middle: need(&self.second, "the middle column")?,
                high: need(&self.third, "the highest column")?,
                strict: self.strict,
            }),
            RuleKind::FixedCombinations | RuleKind::OneHot => {
                if self.group.len() < 2 {
                    return Err("Tick at least two columns.".to_string());
                }
                let columns = self.group.clone();
                Ok(if self.kind == RuleKind::OneHot {
                    Constraint::OneHotEncoding { columns }
                } else {
                    Constraint::FixedCombinations { columns }
                })
            }
            RuleKind::FixedIncrements => {
                let increment = number()?;
                if increment <= 0.0 {
                    return Err("The step must be above 0.".to_string());
                }
                Ok(Constraint::FixedIncrements {
                    column: need(&self.first, "a column")?,
                    increment,
                })
            }
            RuleKind::Compare => Ok(Constraint::Compare {
                column: need(&self.first, "a column")?,
                op: CompareOp::ALL[self.op_index.min(CompareOp::ALL.len() - 1)],
                value: number()?,
            }),
        }
    }
}

fn column_picker(ui: &mut Ui, id: &str, label: &str, value: &mut String, options: &[String]) {
    let name = ui.label(label);
    egui::ComboBox::from_id_salt(id)
        .selected_text(if value.is_empty() {
            "Choose"
        } else {
            value.as_str()
        })
        .show_ui(ui, |ui| {
            for option in options {
                ui.selectable_value(value, option.clone(), option);
            }
        })
        .response
        .labelled_by(name.id);
}

fn draft_form(ui: &mut Ui, draft: &mut DraftRule, numeric: &[String], all: &[String]) {
    ui.horizontal(|ui| {
        let name = ui.label("Kind of rule");
        egui::ComboBox::from_id_salt("rule-kind")
            .selected_text(draft.kind.label())
            .width(310.0)
            .show_ui(ui, |ui| {
                for kind in RuleKind::ALL {
                    ui.selectable_value(&mut draft.kind, kind, kind.label());
                }
            })
            .response
            .labelled_by(name.id);
    });
    ui.add_space(2.0);
    match draft.kind {
        RuleKind::Inequality => {
            ui.horizontal(|ui| {
                column_picker(ui, "rule-low", "Lower", &mut draft.first, numeric);
                column_picker(ui, "rule-high", "Higher", &mut draft.second, numeric);
                ui.checkbox(&mut draft.strict, "Never equal");
            });
        }
        RuleKind::Range => {
            ui.horizontal(|ui| {
                column_picker(ui, "rule-low", "Lowest", &mut draft.first, numeric);
                column_picker(ui, "rule-mid", "Middle", &mut draft.second, numeric);
                column_picker(ui, "rule-high", "Highest", &mut draft.third, numeric);
                ui.checkbox(&mut draft.strict, "Never equal");
            });
        }
        RuleKind::FixedCombinations | RuleKind::OneHot => {
            ui.horizontal_wrapped(|ui| {
                for column in all {
                    let mut ticked = draft.group.contains(column);
                    if ui.checkbox(&mut ticked, column).changed() {
                        if ticked {
                            draft.group.push(column.clone());
                        } else {
                            draft.group.retain(|name| name != column);
                        }
                    }
                }
            });
        }
        RuleKind::FixedIncrements => {
            ui.horizontal(|ui| {
                column_picker(ui, "rule-column", "Column", &mut draft.first, numeric);
                labeled(ui, "Step", |ui| {
                    ui.add(egui::TextEdit::singleline(&mut draft.number).desired_width(80.0))
                });
            });
        }
        RuleKind::Compare => {
            ui.horizontal(|ui| {
                column_picker(ui, "rule-column", "Column", &mut draft.first, numeric);
                let comparison = ui.label("must be");
                egui::ComboBox::from_id_salt("rule-op")
                    .selected_text(
                        CompareOp::ALL[draft.op_index.min(CompareOp::ALL.len() - 1)].symbol(),
                    )
                    .width(60.0)
                    .show_ui(ui, |ui| {
                        for (index, op) in CompareOp::ALL.iter().enumerate() {
                            ui.selectable_value(&mut draft.op_index, index, op.symbol());
                        }
                    })
                    .response
                    .labelled_by(comparison.id);
                labeled(ui, "Number", |ui| {
                    ui.add(egui::TextEdit::singleline(&mut draft.number).desired_width(80.0))
                });
            });
        }
    }
}

pub fn show(app: &mut SynthRouteApp, ui: &mut Ui) {
    screen_header(
        ui,
        "Rules",
        "Rules are things that must be true in every generated row, such as a checkout coming after a checkin. They're optional.",
    );
    let busy = app.is_busy();
    let palette = Palette::of(ui.ctx());
    let Some(project) = app.project.as_mut() else {
        return;
    };
    if !project.has_data() {
        empty_state(
            ui,
            "No tables yet",
            "Add a table on the Data step, and you can add rules here.",
        );
        return;
    }
    let active = project.active_table_name().unwrap_or_default();
    let meta = project
        .metadata
        .tables
        .get(&active)
        .cloned()
        .unwrap_or_default();
    let usable: Vec<String> = meta
        .columns
        .iter()
        .filter(|(name, column)| {
            !meta.is_key(name) && !column.is_sensitive() && column.sdtype.as_str() != "id"
        })
        .map(|(name, _)| name.clone())
        .collect();
    let numeric: Vec<String> = usable
        .iter()
        .filter(|name| {
            meta.columns
                .get(*name)
                .is_some_and(|c| c.sdtype.is_continuous())
        })
        .cloned()
        .collect();

    let mut find = false;
    let mut add_selected = false;
    let mut remove_rule = None;
    let mut add_rule = None;

    let names: Vec<String> = project.metadata.tables.keys().cloned().collect();
    if names.len() > 1 {
        let mut choose = None;
        ui.horizontal_wrapped(|ui| {
            for name in &names {
                if ui.selectable_label(*name == active, name).clicked() {
                    choose = Some(name.clone());
                }
            }
        });
        if let Some(name) = choose {
            project.active_table = Some(name);
            project.draft_rule = DraftRule::default();
        }
    }

    section(ui, "Find rules in the data");
    muted(
        ui,
        "Each rule is found on most of the rows, then checked on the rest. A rule can still be a coincidence, so read each one before adding it.",
    );
    if ui
        .add_enabled(!busy, egui::Button::new("Find rules"))
        .clicked()
    {
        find = true;
    }
    if !project.suggestions.is_empty() {
        ui.add_space(4.0);
        for row in &mut project.suggestions {
            let label = if names.len() > 1 {
                format!("{}: {}", row.table, row.suggestion.rule.describe())
            } else {
                row.suggestion.rule.describe()
            };
            ui.checkbox(&mut row.selected, label);
            ui.indent(("evidence", row.suggestion.rule.describe()), |ui| {
                muted(ui, &row.suggestion.evidence);
            });
        }
        ui.add_space(2.0);
        if ui.button("Add ticked rules").clicked() {
            add_selected = true;
        }
    }

    section(ui, "Add a rule yourself");
    draft_form(ui, &mut project.draft_rule, &numeric, &usable);
    ui.add_space(2.0);
    let built = project.draft_rule.build();
    ui.horizontal(|ui| {
        let ready = built.is_ok();
        if ui
            .add_enabled(ready, egui::Button::new("Add rule"))
            .clicked()
            && let Ok(rule) = &built
        {
            add_rule = Some(rule.clone());
        }
        if let Err(reason) = &built {
            ui.label(RichText::new(reason).color(palette.muted));
        }
    });

    section(ui, "Rules in use");
    if project.rule_count() == 0 {
        muted(
            ui,
            "None yet. Models will still learn patterns, but won't guarantee them.",
        );
    }
    for (table, rules) in &project.rules {
        for (index, rule) in rules.iter().enumerate() {
            ui.horizontal(|ui| {
                if names.len() > 1 {
                    ui.label(format!("{table}: {}", rule.describe()));
                } else {
                    ui.label(rule.describe());
                }
                if ui.small_button("Remove").clicked() {
                    remove_rule = Some((table.clone(), index));
                }
            });
        }
    }

    if find {
        app.find_rules();
    }
    if add_selected {
        app.add_selected_suggestions();
    }
    if let Some(rule) = add_rule {
        app.add_rule(rule);
        if let Some(project) = app.project.as_mut() {
            project.draft_rule = DraftRule::default();
        }
    }
    if let Some((table, index)) = remove_rule {
        app.remove_rule(&table, index);
    }
}

/// The rules screen's pinned actions.
pub fn actions(app: &mut SynthRouteApp, ui: &mut Ui) {
    if primary_button(ui, "Next: train a model", true).clicked() {
        app.screen = Screen::Train;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_complete_draft_builds_its_rule() {
        let draft = DraftRule {
            kind: RuleKind::Inequality,
            first: "a".to_string(),
            second: "b".to_string(),
            strict: true,
            ..DraftRule::default()
        };
        assert_eq!(
            draft.build().unwrap(),
            Constraint::Inequality {
                low: "a".to_string(),
                high: "b".to_string(),
                strict: true
            }
        );
    }

    #[test]
    fn an_incomplete_draft_says_what_is_missing() {
        let draft = DraftRule::default();
        assert_eq!(draft.build().unwrap_err(), "Choose the lower column.");
        let draft = DraftRule {
            kind: RuleKind::OneHot,
            group: vec!["a".to_string()],
            ..DraftRule::default()
        };
        assert_eq!(draft.build().unwrap_err(), "Tick at least two columns.");
        let draft = DraftRule {
            kind: RuleKind::FixedIncrements,
            first: "a".to_string(),
            number: "-5".to_string(),
            ..DraftRule::default()
        };
        assert_eq!(draft.build().unwrap_err(), "The step must be above 0.");
        let draft = DraftRule {
            kind: RuleKind::Compare,
            first: "a".to_string(),
            number: "lots".to_string(),
            ..DraftRule::default()
        };
        assert_eq!(draft.build().unwrap_err(), "Enter a number.");
    }

    #[test]
    fn group_rules_keep_their_kind() {
        let group = vec!["a".to_string(), "b".to_string()];
        let one_hot = DraftRule {
            kind: RuleKind::OneHot,
            group: group.clone(),
            ..DraftRule::default()
        };
        assert!(matches!(
            one_hot.build().unwrap(),
            Constraint::OneHotEncoding { .. }
        ));
        let fixed = DraftRule {
            kind: RuleKind::FixedCombinations,
            group,
            ..DraftRule::default()
        };
        assert!(matches!(
            fixed.build().unwrap(),
            Constraint::FixedCombinations { .. }
        ));
    }

    #[test]
    fn compare_uses_the_chosen_operator() {
        let draft = DraftRule {
            kind: RuleKind::Compare,
            first: "q".to_string(),
            op_index: 2,
            number: "5".to_string(),
            ..DraftRule::default()
        };
        assert_eq!(
            draft.build().unwrap(),
            Constraint::Compare {
                column: "q".to_string(),
                op: CompareOp::Greater,
                value: 5.0
            }
        );
    }
}
