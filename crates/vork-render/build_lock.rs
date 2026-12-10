use serde::Deserialize;
use std::collections::BTreeSet;

#[derive(Deserialize)]
struct Lock {
    package: Vec<Package>,
}

#[derive(Deserialize)]
struct Package {
    name: String,
    version: String,
    source: Option<String>,
    checksum: Option<String>,
    #[serde(default)]
    dependencies: Vec<String>,
}

impl Package {
    fn hash(&self, hash: &mut blake3::Hasher) {
        for field in [
            &*self.name,
            &self.version,
            self.source.as_deref().unwrap_or(""),
            self.checksum.as_deref().unwrap_or(""),
        ] {
            hash.update(&(field.len() as u64).to_le_bytes());
            hash.update(field.as_bytes());
        }
    }
}

impl Lock {
    // Cargo qualifies an edge with a version, then a source, as needed.
    // Git package sources include the locked revision, which the edge omits.
    fn resolve(&self, edge: &str) -> usize {
        let mut fields = edge.splitn(3, ' ');
        let name = fields.next().unwrap();
        let version = fields.next();
        let source = fields
            .next()
            .map(|s| s.strip_prefix('(').unwrap().strip_suffix(')').unwrap());
        let mut matches = self.package.iter().enumerate().filter(|(_, p)| {
            p.name == name
                && version.is_none_or(|v| v == p.version)
                && source.is_none_or(|s| {
                    p.source.as_deref().is_some_and(|id| {
                        id == s || (id.starts_with("git+") && id.split('#').next() == Some(s))
                    })
                })
        });
        // A path package has no source qualifier, even when a registry or
        // git package has the same name and version.
        if source.is_none() && version.is_some() {
            if let Some((i, _)) = matches.clone().find(|(_, p)| p.source.is_none()) {
                return i;
            }
        }
        let (i, _) = matches
            .next()
            .unwrap_or_else(|| panic!("missing locked package {edge}"));
        assert!(matches.next().is_none(), "ambiguous locked package {edge}");
        i
    }

    fn dependency(&self, parent: usize, name: &str) -> usize {
        let p = &self.package[parent];
        let edge = p
            .dependencies
            .iter()
            .find(|edge| edge.split(' ').next() == Some(name))
            .unwrap_or_else(|| panic!("{} has no locked {name} dependency", p.name));
        self.resolve(edge)
    }
}

pub struct RendererPackages {
    lock: Lock,
    naga: Vec<usize>,
    simulation: Vec<usize>,
}

impl RendererPackages {
    pub fn parse(text: &str) -> Self {
        let lock: Lock = toml::from_str(text).expect("parse workspace Cargo.lock");
        let renderer = lock
            .package
            .iter()
            .position(|p| p.name == "vork-render" && p.source.is_none())
            .expect("workspace vork-render package");
        let wgpu = lock.dependency(renderer, "wgpu");
        let core = lock.dependency(wgpu, "wgpu-core");
        let hal = lock.dependency(core, "wgpu-hal");
        let mut naga = vec![lock.dependency(core, "naga")];
        let hal_compiler = lock.dependency(hal, "naga");
        if naga[0] != hal_compiler {
            naga.push(hal_compiler);
        }
        let mut visited: BTreeSet<_> = naga.iter().copied().collect();
        let mut pending = vec![wgpu, lock.dependency(renderer, "wgpu-types")];
        while let Some(i) = pending.pop() {
            if visited.insert(i) {
                for edge in &lock.package[i].dependencies {
                    let name = edge.split(' ').next().unwrap();
                    if name.starts_with("wgpu") {
                        pending.push(lock.resolve(edge));
                    }
                }
            }
        }
        let mut simulation: Vec<_> = visited.into_iter().collect();
        simulation.sort_by_key(|&i| {
            let p = &lock.package[i];
            (&p.name, &p.version, &p.source)
        });
        Self {
            lock,
            naga,
            simulation,
        }
    }

    pub fn naga_identity(&self) -> blake3::Hash {
        let mut hash = blake3::Hasher::new();
        for &compiler in &self.naga {
            self.lock.package[compiler].hash(&mut hash);
        }
        hash.finalize()
    }

    pub fn hash_simulation(
        &self,
        hash: &mut blake3::Hasher,
        mut hash_local: impl FnMut(&str, &mut blake3::Hasher),
    ) {
        for &i in &self.simulation {
            let package = &self.lock.package[i];
            package.hash(hash);
            if package.source.is_none() {
                hash_local(&package.name, hash);
            }
        }
    }

    pub fn hash_package_closure(&self, root_name: &str, hash: &mut blake3::Hasher) {
        let root = self
            .lock
            .package
            .iter()
            .position(|p| p.name == root_name && p.source.is_none())
            .unwrap_or_else(|| panic!("workspace {root_name} package"));
        let mut visited = BTreeSet::new();
        let mut pending = vec![root];
        while let Some(i) = pending.pop() {
            if visited.insert(i) {
                for edge in &self.lock.package[i].dependencies {
                    pending.push(self.lock.resolve(edge));
                }
            }
        }
        let mut ordered: Vec<_> = visited.into_iter().collect();
        ordered.sort_by_key(|&i| {
            let p = &self.lock.package[i];
            (&p.name, &p.version, &p.source)
        });
        for i in ordered {
            self.lock.package[i].hash(hash);
        }
    }
}
