# data/ (not tracked by git)

Each provenance has its own tree: `<source>/{raw,interim,processed}`.

| Folder | Content | May produce research results? |
|---|---|---|
| `synthetic/` | Procedurally generated clips for pipeline tests | **No** |
| `mock_ed/` | Campus students simulating presentations | **No** |
| `public/` | NTU RGB+D, UCF-Crime, Kinetics (pre-training only) | **No** |
| `pahs/` | Real ED CCTV + outcomes from PAHS (access-controlled, IRC/NHRC approved) | **Yes** |

Never copy files between these trees. PAHS data must stay on the approved, encrypted storage;
see `docs/sops/data_handling.md`.
