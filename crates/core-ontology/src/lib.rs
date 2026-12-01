//! Genre cartridge loader and Directed Relationship Graph (`petgraph`) for one-way Vietnamese pronoun rules.

use anyhow::{Context, Result};
use core_types::{CharacterNode, DirectedPronounEdge, Gender};
use petgraph::graph::{DiGraph, NodeIndex};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::path::Path;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct GenreMeta {
    pub genre_id: String,
    pub display_name: String,
    pub style_guide: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ArchetypeRule {
    #[serde(rename = "self")]
    pub self_pronouns: Vec<String>,
    pub target: Vec<String>,
    #[serde(default)]
    pub forbidden: Vec<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DirectedRelationshipPreset {
    pub from_id: String,
    pub to_id: String,
    pub archetype_key: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct GenreProfile {
    pub meta: GenreMeta,
    #[serde(default)]
    pub default_archetypes: HashMap<String, ArchetypeRule>,
    #[serde(default)]
    pub directed_relationships: Vec<DirectedRelationshipPreset>,
    #[serde(default)]
    pub glossary: HashMap<String, String>,
    #[serde(default)]
    pub asr_homophone_traps: HashMap<String, String>,
}

impl GenreProfile {
    /// Parse a genre cartridge from TOML string.
    pub fn from_toml_str(toml_str: &str) -> Result<Self> {
        toml::from_str(toml_str).context("Failed to parse genre cartridge TOML")
    }

    /// Load a genre cartridge from a `.toml` file on disk.
    pub fn from_file(path: &Path) -> Result<Self> {
        let content = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read genre file: {}", path.display()))?;
        Self::from_toml_str(&content)
    }

    /// Load all `.toml` genre cartridges from a directory.
    pub fn load_dir(dir: &Path) -> Result<HashMap<String, Self>> {
        let mut profiles = HashMap::new();
        if !dir.exists() {
            return Ok(profiles);
        }
        for entry in std::fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("toml") {
                let profile = Self::from_file(&path)?;
                profiles.insert(profile.meta.genre_id.clone(), profile);
            }
        }
        Ok(profiles)
    }
}

/// Directed Relationship Graph (DRG) backed by `petgraph::DiGraph`.
/// Every edge is strictly one-way (`Speaker -> Listener`), preventing pronoun role-swapping.
#[derive(Debug, Clone, Default)]
pub struct DirectedRelationshipGraph {
    graph: DiGraph<CharacterNode, DirectedPronounEdge>,
    node_indices: HashMap<String, NodeIndex>,
    edge_lookup: HashMap<(String, String), DirectedPronounEdge>,
}

impl DirectedRelationshipGraph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_genre_profile(profile: &GenreProfile) -> Result<Self> {
        let mut graph = Self::new();
        for relationship in &profile.directed_relationships {
            if !graph.apply_archetype(
                &relationship.from_id,
                &relationship.to_id,
                &relationship.archetype_key,
                profile,
            ) {
                anyhow::bail!(
                    "Genre '{}' references missing archetype '{}' for {} -> {}",
                    profile.meta.genre_id,
                    relationship.archetype_key,
                    relationship.from_id,
                    relationship.to_id
                );
            }
        }
        Ok(graph)
    }

    /// Insert or update a character node.
    pub fn upsert_character(&mut self, node: CharacterNode) {
        if let Some(&idx) = self.node_indices.get(&node.id) {
            self.graph[idx] = node;
        } else {
            let id = node.id.clone();
            let idx = self.graph.add_node(node);
            self.node_indices.insert(id, idx);
        }
    }

    /// Resolve `alias_of` chain (e.g. masked identity -> real identity) with cycle guard.
    pub fn resolve_effective_id<'a>(&'a self, id: &'a str) -> &'a str {
        let mut current = id;
        for _ in 0..8 {
            let Some(node) = self.get_character(current) else {
                return current;
            };
            match node.alias_of.as_deref() {
                Some(target) if target != current => current = target,
                _ => return current,
            }
        }
        current
    }

    pub fn get_character(&self, id: &str) -> Option<&CharacterNode> {
        self.node_indices.get(id).map(|&idx| &self.graph[idx])
    }

    /// Set or replace a one-way directed pronoun edge (`from_id -> to_id`).
    pub fn set_directed_edge(&mut self, edge: DirectedPronounEdge) {
        let from_idx = self.ensure_node(&edge.from_id);
        let to_idx = self.ensure_node(&edge.to_id);
        if let Some(existing) = self.graph.find_edge(from_idx, to_idx) {
            self.graph[existing] = edge.clone();
        } else {
            self.graph.add_edge(from_idx, to_idx, edge.clone());
        }
        self.edge_lookup
            .insert((edge.from_id.clone(), edge.to_id.clone()), edge);
    }

    fn ensure_node(&mut self, id: &str) -> NodeIndex {
        if let Some(&idx) = self.node_indices.get(id) {
            idx
        } else {
            let node = CharacterNode {
                id: id.to_string(),
                name: id.to_string(),
                gender: Gender::Unknown,
                role: String::new(),
                alias_of: None,
            };
            let idx = self.graph.add_node(node);
            self.node_indices.insert(id.to_string(), idx);
            idx
        }
    }

    /// Query the single directed rule from `speaker_id` to `listener_id`.
    /// Never returns the reverse edge (`listener_id -> speaker_id`).
    pub fn get_directed_rule(
        &self,
        speaker_id: &str,
        listener_id: &str,
    ) -> Option<&DirectedPronounEdge> {
        if let Some(edge) = self
            .edge_lookup
            .get(&(speaker_id.to_string(), listener_id.to_string()))
        {
            return Some(edge);
        }
        let eff_speaker = self.resolve_effective_id(speaker_id);
        let eff_listener = self.resolve_effective_id(listener_id);
        self.edge_lookup
            .get(&(eff_speaker.to_string(), eff_listener.to_string()))
    }

    /// Apply a named archetype from a `GenreProfile` to create a one-way edge.
    pub fn apply_archetype(
        &mut self,
        from_id: &str,
        to_id: &str,
        archetype_key: &str,
        profile: &GenreProfile,
    ) -> bool {
        let Some(rule) = profile.default_archetypes.get(archetype_key) else {
            return false;
        };
        self.set_directed_edge(DirectedPronounEdge {
            from_id: from_id.to_string(),
            to_id: to_id.to_string(),
            self_pronouns: rule.self_pronouns.clone(),
            target_pronouns: rule.target.clone(),
            forbidden_words: rule.forbidden.clone(),
        });
        true
    }

    pub fn characters(&self) -> Vec<CharacterNode> {
        self.graph.node_weights().cloned().collect()
    }

    pub fn edges(&self) -> Vec<DirectedPronounEdge> {
        self.edge_lookup.values().cloned().collect()
    }
}

/// Stack for saving/restoring `DirectedRelationshipGraph` across flashback scenes.
#[derive(Debug, Default)]
pub struct SeriesStateStack {
    snapshots: Vec<DirectedRelationshipGraph>,
}

impl SeriesStateStack {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_flashback(&mut self, current: &DirectedRelationshipGraph) {
        self.snapshots.push(current.clone());
    }

    pub fn pop_flashback(&mut self) -> Option<DirectedRelationshipGraph> {
        self.snapshots.pop()
    }

    pub fn depth(&self) -> usize {
        self.snapshots.len()
    }
}

/// Tracks recently visible speakers within a sliding time window (default 5000ms) for off-screen cues.
#[derive(Debug, Default)]
pub struct ScenePresenceStack {
    recent: VecDeque<(u64, String)>,
    window_ms: u64,
}

impl ScenePresenceStack {
    pub fn new(window_ms: u64) -> Self {
        Self {
            recent: VecDeque::new(),
            window_ms,
        }
    }

    pub fn record_presence(&mut self, timestamp_ms: u64, character_id: String) {
        self.prune(timestamp_ms);
        self.recent.push_back((timestamp_ms, character_id));
    }

    pub fn most_recent_speaker(&mut self, timestamp_ms: u64) -> Option<&str> {
        self.prune(timestamp_ms);
        self.recent.back().map(|(_, id)| id.as_str())
    }

    fn prune(&mut self, now_ms: u64) {
        while let Some((ts, _)) = self.recent.front() {
            if now_ms.saturating_sub(*ts) > self.window_ms {
                self.recent.pop_front();
            } else {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn genre_profile_builds_only_explicit_directed_relationships() {
        let profile = GenreProfile::from_toml_str(
            r#"
[meta]
genre_id = "test"
display_name = "Test"
style_guide = "Modern dialogue"

[default_archetypes]
"A -> B" = { self = ["anh"], target = ["em"], forbidden = ["ta"] }
"B -> A" = { self = ["em"], target = ["anh"], forbidden = ["ngươi"] }

[[directed_relationships]]
from_id = "A"
to_id = "B"
archetype_key = "A -> B"
"#,
        )
        .unwrap();

        let graph = DirectedRelationshipGraph::from_genre_profile(&profile).unwrap();
        assert_eq!(
            graph.get_directed_rule("A", "B").unwrap().self_pronouns,
            vec!["anh"]
        );
        assert!(graph.get_directed_rule("B", "A").is_none());
    }

    #[test]
    fn genre_profile_rejects_relationships_with_missing_archetypes() {
        let profile = GenreProfile::from_toml_str(
            r#"
[meta]
genre_id = "test"
display_name = "Test"
style_guide = "Modern dialogue"

[[directed_relationships]]
from_id = "A"
to_id = "B"
archetype_key = "missing"
"#,
        )
        .unwrap();

        assert!(DirectedRelationshipGraph::from_genre_profile(&profile).is_err());
    }

    #[test]
    fn urban_teacher_preset_loads_bidirectional_character_rules() {
        let profile =
            GenreProfile::from_toml_str(include_str!("../../../genres/urban_teacher_romance.toml"))
                .unwrap();
        let graph = DirectedRelationshipGraph::from_genre_profile(&profile).unwrap();

        assert_eq!(
            graph
                .get_directed_rule("Trịnh Vũ", "Hứa An Nhiên")
                .unwrap()
                .self_pronouns,
            vec!["tôi", "anh"]
        );
        assert_eq!(
            graph
                .get_directed_rule("Hứa An Nhiên", "Trịnh Vũ")
                .unwrap()
                .self_pronouns,
            vec!["tôi", "em"]
        );
    }

    #[test]
    fn test_directed_edge_never_swaps_roles() {
        let mut graph = DirectedRelationshipGraph::new();
        graph.upsert_character(CharacterNode {
            id: "HUSBAND".into(),
            name: "Phó Thanh Thần".into(),
            gender: Gender::Male,
            role: "Phu quân".into(),
            alias_of: None,
        });
        graph.upsert_character(CharacterNode {
            id: "WIFE".into(),
            name: "Hàn Vân Nương".into(),
            gender: Gender::Female,
            role: "Nương tử".into(),
            alias_of: None,
        });

        graph.set_directed_edge(DirectedPronounEdge {
            from_id: "WIFE".into(),
            to_id: "HUSBAND".into(),
            self_pronouns: vec!["thiếp".into()],
            target_pronouns: vec!["chàng".into()],
            forbidden_words: vec!["nàng".into(), "ta".into()],
        });

        let wife_to_husband = graph.get_directed_rule("WIFE", "HUSBAND").unwrap();
        assert_eq!(wife_to_husband.target_pronouns, vec!["chàng"]);
        assert!(
            wife_to_husband
                .forbidden_words
                .contains(&"nàng".to_string())
        );
        assert!(graph.get_directed_rule("HUSBAND", "WIFE").is_none());
    }

    #[test]
    fn test_flashback_stack_restores_state() {
        let mut graph = DirectedRelationshipGraph::new();
        graph.set_directed_edge(DirectedPronounEdge {
            from_id: "A".into(),
            to_id: "B".into(),
            self_pronouns: vec!["thần thiếp".into()],
            target_pronouns: vec!["bệ hạ".into()],
            forbidden_words: vec!["trẫm".into()],
        });

        let mut stack = SeriesStateStack::new();
        stack.push_flashback(&graph);
        graph.set_directed_edge(DirectedPronounEdge {
            from_id: "A".into(),
            to_id: "B".into(),
            self_pronouns: vec!["muội".into()],
            target_pronouns: vec!["huynh".into()],
            forbidden_words: vec![],
        });
        assert_eq!(
            graph.get_directed_rule("A", "B").unwrap().target_pronouns,
            vec!["huynh"]
        );

        let restored = stack.pop_flashback().unwrap();
        assert_eq!(
            restored
                .get_directed_rule("A", "B")
                .unwrap()
                .target_pronouns,
            vec!["bệ hạ"]
        );
    }
}
