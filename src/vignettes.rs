//! Run the Markdown itself as doctests and check the reader index.
#[doc = include_str!("../docs/examples/TEMPLATE.md")]
pub mod template {}

macro_rules! vignettes {
    ($($name:ident => $file:literal,)*) => {
        $(
            #[doc = include_str!(concat!("../docs/examples/", $file))]
            pub mod $name {}
        )*
        #[cfg(test)]
        const PAGES: &[&str] = &[$($file,)*];
    };
}

vignettes! {
    chain_ladder => "deterministic/chain-ladder.md",
    bornhuetter_ferguson => "deterministic/bornhuetter-ferguson.md",
    benktander => "deterministic/benktander.md",
    cape_cod => "deterministic/cape-cod.md",
    mack => "mack-chain-ladder-raa.md",
}

#[test]
fn registration() -> std::io::Result<()> {
    use std::{collections::BTreeSet, fs, path::Path};
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/examples");
    let index = fs::read_to_string(root.join("README.md"))?;
    let mut expected = BTreeSet::new();
    for &file in PAGES {
        let path = root.join(file);
        let page = fs::read_to_string(&path)?;
        assert!(
            page.lines().any(|line| line == "```rust"),
            "Missing Rust block in {file}"
        );
        assert!(
            page.contains("assert!(") || page.contains("assert_eq!("),
            "Missing check in {file}"
        );
        assert!(expected.insert(path), "Duplicate vignette {file}");
    }
    // This portfolio walkthrough is reconciled from JSON and CSV in CI.
    expected.insert(root.join("one-year-reserve-capital.md"));
    for path in &expected {
        let file = path
            .strip_prefix(&root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        assert!(index.contains(&format!("]({file})")), "Unlisted {file}");
    }
    let mut dirs = vec![root.clone()];
    while let Some(dir) = dirs.pop() {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if entry.file_type()?.is_dir() {
                dirs.push(path);
            } else if path.extension().is_some_and(|ext| ext == "md")
                && path != root.join("README.md")
                && path != root.join("TEMPLATE.md")
            {
                assert!(expected.remove(&path), "Unregistered vignette {path:?}");
            }
        }
    }
    assert!(expected.is_empty(), "Missing pages {expected:?}");
    Ok(())
}
