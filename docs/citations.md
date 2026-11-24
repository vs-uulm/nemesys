# Scientific Publications & Citation Guide

This repository contains an integrated proof-of-concept implementation of concepts, methods, and algorithms developed during the dissertation of **Stephan Kleber** ([ORCID 0000-0001-9836-4897](https://orcid.org/0000-0001-9836-4897)), *Institute of Distributed Systems, Ulm University*.

**Code author:** Stephan Kleber ([stephan.kleber@rwu.de](mailto:stephan.kleber@rwu.de)), formerly *Institute of Distributed Systems, Ulm University*

---

## 1. NEMESYS & FMS (WOOT 2018)

**NEMESYS: NEtwork MEssage Syntax analysYS *and* FMS: Format Match Score**

- **Paper authors:** Stephan Kleber, Henning Kopp, and Frank Kargl, *Institute of Distributed Systems, Ulm University*
- **Paper link:** <https://www.usenix.org/conference/woot18/presentation/kleber>
- **USENIX BibTeX export:** <https://www.usenix.org/biblio/export/bibtex/220576>
- **Entry points:** `scripts/nemesys.py` (`-f original -s 0.6`), `scripts/nemesys_eval.py direct`, `scripts/nemesys_eval.py deviation-plot`

**Method summary:**
**NEMESYS** derives field boundaries from the distribution of value changes throughout individual messages, exploiting intrinsic structural features contained within each single message rather than comparing multiple messages with each other.
The repository also provides the reference implementation of the **Format Match Score (FMS)**, the first quantitative measure of the quality of a message format inference against protocol dissectors.

**Recommended citation:**
> S. Kleber, H. Kopp, and F. Kargl: "NEMESYS: Network Message Syntax Reverse Engineering by Analysis of the Intrinsic Structure of Individual Messages", in *12th USENIX Workshop on Offensive Technologies (WOOT 18)*, Baltimore, MD, USA, 2018.

```bibtex
@inproceedings{kleber2018nemesys,
  author    = {Stephan Kleber and Henning Kopp and Frank Kargl},
  title     = {{NEMESYS}: Network Message Syntax Reverse Engineering by Analysis of the Intrinsic Structure of Individual Messages},
  booktitle = {12th USENIX Workshop on Offensive Technologies (WOOT 18)},
  year      = {2018},
  address   = {Baltimore, MD, USA},
  publisher = {USENIX Association},
  url       = {https://www.usenix.org/conference/woot18/presentation/kleber}
}
```

---

## 2. NEMETYL (INFOCOM 2020)

**NEMETYL: NEtwork MEssage TYpe identification by aLignment**

- **Paper authors:** Stephan Kleber, Rens W. van der Heijden, and Frank Kargl, *Institute of Distributed Systems, Ulm University*
- **Preprint link:** <https://arxiv.org/abs/2002.03391>
- **Entry points:** `scripts/nemetyl.py`, `scripts/nemetyl_eval.py`, `batch/eval-nemetyl.sh`

**Method summary:**
**NEMETYL** discriminates protocol message types from each other by using Canberra dissimilarity as a continuous segment similarity feature on structural segments inferred by NEMESYS, aligning similar segments across messages, and clustering messages based on their alignment scores.

**Recommended citation:**
> S. Kleber, R. W. van der Heijden, and F. Kargl: "Message Type Identification of Binary Network Protocols using Continuous Segment Similarity", in *IEEE International Conference on Computer Communications (INFOCOM)*, 2020.

```bibtex
@inproceedings{kleber2020nemetyl,
  author    = {Stephan Kleber and Rens W. van der Heijden and Frank Kargl},
  title     = {Message Type Identification of Binary Network Protocols using Continuous Segment Similarity},
  booktitle = {IEEE International Conference on Computer Communications (INFOCOM)},
  year      = {2020},
  publisher = {IEEE},
  url       = {https://arxiv.org/abs/2002.03391}
}
```

---

## 3. NEMEFTR — Network Message Field Type Classification (DSN / DCDS 2022)

**Network Message Field Type Classification and Recognition**

- **Paper authors:**
  - Stephan Kleber and Frank Kargl, *Institute of Distributed Systems, Ulm University*
  - Milan Stute and Matthias Hollick, *Secure Mobile Networking Lab, Technical University of Darmstadt*
- **Entry points:** `scripts/nemeftr.py`, `scripts/nemeftr_eval.py`, `batch/eval-nemeftr.sh`

**Method summary:**
**Network Message Field Type Classification (NEMEFTR)** is the first generic method to analyze message field data types in unknown binary protocols by clustering segments of the same data type using Canberra dissimilarity and DBSCAN clustering as a form of semantic deduction.

**Recommended citation:**
> Stephan Kleber, Milan Stute, Matthias Hollick, and Frank Kargl: "Network Message Field Type Classification and Recognition for Unknown Binary Protocols", in *Proceedings of the DSN Workshop on Data-Centric Dependability and Security (DCDS)*, Baltimore, Maryland, USA: IEEE/IFIP, 2022.

```bibtex
@inproceedings{kleber2022nemeftr,
  author    = {Stephan Kleber and Milan Stute and Matthias Hollick and Frank Kargl},
  title     = {Network Message Field Type Classification and Recognition for Unknown Binary Protocols},
  booktitle = {Proceedings of the DSN Workshop on Data-Centric Dependability and Security (DCDS)},
  year      = {2022},
  address   = {Baltimore, MD, USA},
  publisher = {IEEE/IFIP}
}
```

---

## 4. NEMEPCA — PCA for Network Message Segmentation (CNS 2022)

**Refining Network Message Segmentation with Principal Component Analysis**

- **Paper authors:** Stephan Kleber and Frank Kargl, *Institute of Distributed Systems, Ulm University*
- **Entry points:** `scripts/nemesys.py` (default `emzcPCAmocoSF`), `scripts/nemesys_eval.py full`, `batch/eval-nemesys.sh`

**Method summary:**
**PCA for Network Message Segmentation (NEMEPCA)** refines the approximation of initial field boundary inference. It uses Principal Component Analysis (PCA) to discover linearly correlated variance across sets of similar message segments and relocates the boundaries of the initial coarse segmentation to more accurately match the true protocol fields.

**Recommended citation:**
> Stephan Kleber and Frank Kargl: "Refining Network Message Segmentation with Principal Component Analysis", in *Proceedings of the Tenth Annual IEEE Conference on Communications and Network Security (CNS)*, Austin, TX, USA: IEEE, 2022.

```bibtex
@inproceedings{kleber2022nemepca,
  author    = {Stephan Kleber and Frank Kargl},
  title     = {Refining Network Message Segmentation with Principal Component Analysis},
  booktitle = {Proceedings of the Tenth Annual IEEE Conference on Communications and Network Security (CNS)},
  year      = {2022},
  address   = {Austin, TX, USA},
  publisher = {IEEE}
}
```
