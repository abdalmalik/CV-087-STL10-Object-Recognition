# data/

Default location of the STL-10 dataset and of the feature/vocabulary caches.
Everything in this folder except this README is git-ignored.

Because the project lives in OneDrive, it is better to keep the data **outside** it
(OneDrive would otherwise try to upload ~6 GB):

```powershell
setx STL10_DATA_DIR "$HOME\stl10_data"
```

Open a new terminal afterwards. `scripts/download_data.py` then creates:

```
<data_dir>/
├── raw/stl10_binary/   train_X.bin, train_y.bin, test_X.bin, test_y.bin,
│                       unlabeled_X.bin, class_names.txt, fold_indices.txt
└── cache/              dense-SIFT descriptors, vocabularies, test encodings
                        (safe to delete; rebuilt when needed)
```

Precedence: `--data-dir` on the command line > `STL10_DATA_DIR` > `paths.data_dir` in the YAML config > `./data`.
