"""Correct BibTeX author lists/pages for verified references."""
import io
import re

P = "ijf-latex/references.bib"
s = io.open(P, encoding="utf-8").read()

entries = {
"challu2023": """@inproceedings{challu2023,
  author = {Challu, Cristian and Olivares, Kin G. and Oreshkin, Boris N. and Ramirez, Federico Garza and Canseco, Max Mergenthaler and Dubrawski, Artur},
  title = {{N-HiTS}: Neural Hierarchical Interpolation for Time Series Forecasting},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2023},
  volume = {37},
  number = {6},
  pages = {6989--6997}
}""",
"maravall2016": """@incollection{maravall2016,
  author = {Maravall, Agust\\'in},
  title = {A Sometimes Nonadmissible 3-Component Canonical Decomposition},
  booktitle = {Handbook on Seasonal Adjustment},
  publisher = {Eurostat},
  year = {2016},
  pages = {232},
  chapter = {Section 10.8.2}
}""",
"nie2023": """@inproceedings{nie2023,
  author = {Nie, Yuqi and Nguyen, Nam H. and Sinthong, Phanwadee and Kalagnanam, Jayant},
  title = {A Time Series is Worth 64 Words: Long-Term Forecasting with Transformers},
  booktitle = {International Conference on Learning Representations},
  year = {2023},
  pages = {1--24}
}""",
"oreshkin2020": """@inproceedings{oreshkin2020,
  author = {Oreshkin, Boris N. and Carpov, Dmitri and Chapados, Nicolas and Bengio, Yoshua},
  title = {{N-BEATS}: Neural Basis Expansion Analysis for Interpretable Time Series Forecasting},
  booktitle = {International Conference on Learning Representations},
  year = {2020},
  pages = {1--31}
}""",
"panta2026": """@inproceedings{panta2026,
  author = {Panta, Sanjeev and Yuan, Xu and Chen, Li and Tzeng, Nian-Feng},
  title = {Revisiting the Seasonal Trend Decomposition for Enhanced Time Series Forecasting},
  booktitle = {IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  year = {2026},
  pages = {5141--5145}
}""",
"wang2024": """@inproceedings{wang2024,
  author = {Wang, Shiyu and Wu, Haixu and Shi, Xiaoming and Hu, Tengge and Luo, Huakun and Ma, Lintao and Zhang, James and Zhou, Jun},
  title = {{TimeMixer}: Decomposable Multiscale Mixing for Time Series Forecasting},
  booktitle = {International Conference on Learning Representations},
  year = {2024},
  pages = {38626--38652}
}""",
"wu2021": """@inproceedings{wu2021,
  author = {Wu, Haixu and Xu, Jiehui and Wang, Jianmin and Long, Mingsheng},
  title = {{Autoformer}: Decomposition Transformers with Auto-Correlation for Long-Term Series Forecasting},
  booktitle = {Advances in Neural Information Processing Systems},
  volume = {34},
  year = {2021},
  pages = {22419--22430}
}""",
"zeng2023": """@inproceedings{zeng2023,
  author = {Zeng, Ailing and Chen, Muxi and Zhang, Lei and Xu, Qiang},
  title = {Are Transformers Effective for Time Series Forecasting?},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year = {2023},
  pages = {11121--11128}
}""",
"zhao2025": """@misc{zhao2025,
  author = {Zhao, Zhiyuan and Ni, Juntong and Xu, Shangqing and Liu, Haoxin and Jin, Wei and Prakash, B. Aditya},
  title = {{TimeRecipe}: A Time-Series Forecasting Recipe via Benchmarking Module Level Effectiveness},
  year = {2025},
  eprint = {2506.06482},
  archivePrefix = {arXiv}
}""",
"sophaken2026": """@misc{sophaken2026,
  author = {Sophaken, Chotanansub and Rattanakornphan, Thanadej and Charoenpoonpanich, Piyanon and Amornbunchornvej, Chainarong},
  title = {{LGTD}: Local-Global Trend Decomposition for Season-Length-Free Time Series Analysis},
  year = {2026},
  eprint = {2601.04820},
  archivePrefix = {arXiv}
}""",
"niu2026": """@misc{niu2026,
  author = {Niu, Yiming and Deng, Jinliang and Guo, Jingcai and Wang, Hao and Zhu, Xiaofeng and Tong, Yongxin},
  title = {{PhaseFormer+}: A Unified Phase-Aligned View of Periodicity and Trend for Efficient Time-Series Forecasting},
  year = {2026},
  eprint = {2612.21699},
  archivePrefix = {arXiv}
}""",
"zha2026": """@misc{zha2026,
  author = {Zha, Yaohua and Wu, Hai and Xia, Shu-Tao},
  title = {{DST-Net}: Decomposed Spatio-Temporal Network for Time Series Forecasting},
  year = {2026},
  eprint = {2610.21123},
  archivePrefix = {arXiv}
}""",
"guo2024": """@misc{guo2024,
  author = {Guo, Pengxin and Jin, Pengrong and Li, Ziyue and Bai, Lei and Zhang, Yu},
  title = {Online Test-Time Adaptation of Spatial-Temporal Traffic Flow Forecasting},
  year = {2024},
  eprint = {2401.04148},
  archivePrefix = {arXiv}
}""",
"jutte2026": """@misc{jutte2026,
  author = {Jutte, Annemarie and Ahmed, Faizan and Linssen, Jeroen and van Keulen, Maurice},
  title = {{ConceptCF}: Concept-Based Counterfactuals for the Explainability of Time Series},
  year = {2026},
  eprint = {2607.18748},
  archivePrefix = {arXiv}
}""",
}

for key, entry in entries.items():
    pat = re.compile(r"@\w+\{" + re.escape(key) + r",.*?\n\}", re.S)
    if not pat.search(s):
        raise SystemExit(f"entry not found: {key}")
    s = pat.sub(entry, s, count=1)

io.open(P, "w", encoding="utf-8").write(s)
print("updated", len(entries), "bib entries")
