"""Script pembuat manifest dataset bersih 4 kelas SRS (read-only & reusable).

Script ini mengurasi 5 sumber dataset fundus retina di dalam folder ``datasets/``
tanpa memindahkan, menyalin, atau memodifikasi satu pun berkas asli di disk:
1. ``OIA-ODIR`` (Tulang punggung klinis level-mata: ``test`` emas dari
   ``On-site + Off-site Test Set``, serta ``train`` 85% / ``val`` 15% secara
   *patient-grouped stratified* dari ``Training Set``).
2. ``CSDI-main`` (Suplemen ``train``: ``score >= 3.0 -> cataract`` dan
   ``score < 1.0 -> normal``, lengkap dengan ``crop_bbox`` on-the-fly untuk
   membuang kotak putih anonimisasi klinis tanpa mengedit berkas mentah).
3. ``gunavenkatdoddi-kaggle`` (Suplemen ``train``: hanya ``cataract/*.png`` dan
   ``glaucoma/*.png`` HD unik yang bebas tumpang tindih dengan CSDI/ODIR/FD3611).
4. ``FD3611`` (Suplemen ``train``: ``Diabetic_Retinopathy`` + ``Normal`` yang
   cocok dengan ``fd3611_master_metadata.csv``, bebas konflik lintas kelas,
   *patient-grouped capped sampling* untuk ``Normal``, dan flag alpha composite).
5. ``EyePACS-AIROGS-light-V2`` (Suplemen ``train``: hanya ``RG -> glaucoma``
   yang telah dideduplikasi internal, bebas bocor lintas dataset, dan di-*cap*
   seimbang ``EyePACS-DEV`` / ``EyePACS-TRAIN``; ``NRG`` dikecualikan 100%).

Contoh eksekusi menggunakan virtual environment proyek:
    .\\.venv\\Scripts\\python.exe experiments/common/build_manifest.py
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit

# Tambahkan direktori experiments/common ke sys.path agar modul audit_dataset
# dapat diimpor langsung baik saat dijalankan sebagai script maupun modul (-m).
THIS_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = THIS_DIR.parent.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from audit_dataset import (  # noqa: E402
    DHASH_CHUNK_SPECS,
    MODEL_INPUT_SIZE,
    OIA_ODIR_KNOWN_PREPROCESSED,
    SRS_CLASSES,
    DatasetDiscoveryInfo,
    ImageAuditResult,
    _build_stage2_signature,
    discover_target_datasets,
    hamming_distance_64,
    run_parallel_image_audit,
    verify_near_duplicate_structure,
)

# =============================================================================
# KONSTANTA KONTRAK KANONIK BACKEND & DATABASE IRISVISION AI
# =============================================================================
CANONICAL_CLASS_TO_IDX: dict[str, int] = {
    "cataract": 0,
    "diabetic_retinopathy": 1,
    "glaucoma": 2,
    "normal": 3,
}
CANONICAL_SRS_LABEL_MAP: dict[str, str] = {
    "cataract": "KATARAK",
    "diabetic_retinopathy": "DR",
    "glaucoma": "GLAUKOMA",
    "normal": "NORMAL",
}
MANIFEST_COLUMNS: tuple[str, ...] = (
    "filepath",
    "split",
    "class_name",
    "class_idx",
    "srs_label",
    "source_dataset",
    "source_subset",
    "patient_id",
    "eye_side",
    "crop_bbox",
    "needs_alpha_composite",
)

# Enam berkas klinis CSDI (.jpg) yang terverifikasi masih menyisakan piksel
# kotak putih anonimisasi di dalam area fundus_region pasca-crop (lihat laporan
# suplemen bagian 3.1). Keenamnya wajib dikecualikan agar tidak memicu shortcut.
CSDI_EXCLUDED_WHITE_BOX_FILES: frozenset[str] = frozenset(
    {
        "DJD1.jpg",
        "HJX1.jpg",
        "HJX2.jpg",
        "LSH1.jpg",
        "LSH2.jpg",
        "NSY1.jpg",
    }
)

# Urutan kelangkaan kelas SRS di OIA-ODIR untuk stratifikasi level-pasien:
# pasien dengan mata penyakit minoritas diprioritaskan ke stratum kelas langka
# agar proporsi GLAUKOMA dan KATARAK di split val terjaga presisi.
RARITY_PRIORITY_ORDER: dict[str, int] = {
    "glaucoma": 0,
    "cataract": 1,
    "diabetic_retinopathy": 2,
    "normal": 3,
}


# =============================================================================
# STRUKTUR DATA MANIFEST & GRAF DUPLIKAT
# =============================================================================
@dataclass(frozen=True)
class ManifestEntry:
    """Representasi satu baris citra terkurasi pada ``dataset_manifest.csv``."""

    filepath: str
    split: str  # "train" | "val" | "test"
    class_name: str  # "cataract" | "diabetic_retinopathy" | "glaucoma" | "normal"
    class_idx: int  # 0 | 1 | 2 | 3
    srs_label: str  # "KATARAK" | "DR" | "GLAUKOMA" | "NORMAL"
    source_dataset: str
    source_subset: str
    patient_id: str
    eye_side: str  # "left" | "right" | ""
    crop_bbox: str  # "" atau "x1,y1,x2,y2"
    needs_alpha_composite: int  # 0 atau 1
    result_idx: int  # Indeks ke list ImageAuditResult untuk verifikasi & hitung RGB

    def to_csv_dict(self) -> dict[str, Any]:
        """Mengonversi entri menjadi dictionary sesuai urutan kolom skema CSV."""
        return {
            "filepath": self.filepath,
            "split": self.split,
            "class_name": self.class_name,
            "class_idx": self.class_idx,
            "srs_label": self.srs_label,
            "source_dataset": self.source_dataset,
            "source_subset": self.source_subset,
            "patient_id": self.patient_id,
            "eye_side": self.eye_side,
            "crop_bbox": self.crop_bbox,
            "needs_alpha_composite": self.needs_alpha_composite,
        }


@dataclass(frozen=True)
class VerifiedDupEdge:
    """Representasi pasangan duplikat terverifikasi antar dua citra di disk."""

    idx_a: int
    idx_b: int
    match_kind: str  # "sha256" | "strict_near_dup" | "conservative_near_dup"
    hamming: int
    grad_r: float
    rgb_r: float
    mae: float


# =============================================================================
# UTILITAS GRAF DUPLIKAT 2-TAHAP (SHA-256 + INSCRIBED-FOV DHASH + GRADIEN HIJAU)
# =============================================================================
def _popcount_uint64_array(arr: np.ndarray) -> np.ndarray:
    """Menghitung jumlah bit '1' (popcount) secara vektorisasi pada array uint64.

    Tujuan:
        Mempercepat perhitungan jarak Hamming pada bucket dHash berukuran besar
        tanpa melewatkan satu pun bucket (*zero skipped oversized buckets*).
    Cara Kerja:
        Menerapkan algoritma *SIMD Within A Register* (SWAR) 64-bit paralel
        menggunakan operasi bitwise NumPy murni sehingga jutaan XOR dihitung
        dalam hitungan milidetik.
    Alasan Pentingnya di Deep Learning:
        Pada audit puluhan ribu citra fundus, sebagian bucket dHash dapat berisi
        ratusan gambar dengan iluminasi serupa. Vektorisasi memastikan seluruh
        pasangan kandidat ``Hamming <= 4`` diperiksa 100% tanpa celah kebocoran.
    Parameter:
        arr (np.ndarray): Array NumPy bertipe ``np.uint64`` hasil XOR dua hash.
    Return:
        np.ndarray: Array ``np.uint8`` berisi jarak Hamming (``0..64``).
    """
    x = arr.astype(np.uint64, copy=True)
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + (
        (x >> np.uint64(2)) & np.uint64(0x3333333333333333)
    )
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.uint8)


def build_global_duplicate_graph(
    results: list[ImageAuditResult],
    max_hamming: int = 4,
) -> tuple[
    list[VerifiedDupEdge],
    dict[int, list[VerifiedDupEdge]],
    dict[int, list[VerifiedDupEdge]],
]:
    """Membangun graf ketetanggaan duplikat global (SHA-256 & Near-Duplicate 2-Tahap).

    Tujuan:
        Menemukan seluruh pasangan gambar identik maupun near-duplicate lintas
        5 dataset dalam satu kali pemindaian terpusat agar setiap aturan kurasi
        dataset dapat memeriksa kebocoran dalam waktu ``O(1)``.
    Cara Kerja:
        1. Mengelompokkan seluruh gambar valid berdasarkan ``sha256`` untuk
           mencatat semua pasangan ``match_kind="sha256"``.
        2. Mengindeks ``fov_dhash`` 64-bit ke dalam 5 tabel *pigeonhole*
           (``13+13+13+13+12`` bit) untuk seluruh gambar non-degeneratif
           (``5 <= bit_count <= 59``).
        3. Mengevaluasi kandidat ``Hamming <= 4`` dengan fungsi Tahap-2
           ``verify_near_duplicate_structure()`` dari ``audit_dataset.py``, lalu
           membedakan pasangan **ketat** (``grad_r >= 0.90 & rgb_r >= 0.97``)
           dan pasangan **konservatif** (``mae <= 0.035 & rgb_r >= 0.88``).
    Alasan Pentingnya di Deep Learning:
        Memisahkan ambang ketat vs konservatif memungkinkan deduplikasi presisi
        tinggi pada citra lintas resolusi/augmentasi sekaligus perlindungan
        ekstra konservatif terhadap *hold-out test set* ``OIA-ODIR``.
    Parameter:
        results (list[ImageAuditResult]): Daftar hasil inspeksi seluruh citra.
        max_hamming (int): Ambang jarak Hamming maksimum Tahap-1 (default ``4``).
    Return:
        tuple: ``(all_edges, strict_adj, conservative_adj)`` di mana ``strict_adj``
        memuat sisi ``sha256`` + ``strict_near_dup``, sedangkan ``conservative_adj``
        memuat ketiganya (termasuk ``conservative_near_dup``).
    """
    all_edges: list[VerifiedDupEdge] = []
    strict_adj: dict[int, list[VerifiedDupEdge]] = defaultdict(list)
    conservative_adj: dict[int, list[VerifiedDupEdge]] = defaultdict(list)
    visited_pairs: set[tuple[int, int]] = set()

    def _register_edge(edge: VerifiedDupEdge) -> None:
        all_edges.append(edge)
        conservative_adj[edge.idx_a].append(edge)
        conservative_adj[edge.idx_b].append(edge)
        if edge.match_kind in {"sha256", "strict_near_dup"}:
            strict_adj[edge.idx_a].append(edge)
            strict_adj[edge.idx_b].append(edge)

    # 1. Exact SHA-256 Duplicate Edges
    by_sha: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(results):
        if not r.is_corrupt:
            by_sha[r.sha256].append(idx)

    for idxs in by_sha.values():
        if len(idxs) < 2:
            continue
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                ia, ib = (idxs[i], idxs[j]) if idxs[i] < idxs[j] else (idxs[j], idxs[i])
                visited_pairs.add((ia, ib))
                dist = hamming_distance_64(results[ia].fov_dhash, results[ib].fov_dhash)
                _register_edge(
                    VerifiedDupEdge(
                        idx_a=ia,
                        idx_b=ib,
                        match_kind="sha256",
                        hamming=dist,
                        grad_r=1.0,
                        rgb_r=1.0,
                        mae=0.0,
                    )
                )

    # 2. Stage-1 5-Chunk Pigeonhole Bucketing (tanpa skip bucket besar)
    buckets: list[dict[int, list[int]]] = [defaultdict(list) for _ in range(5)]
    for idx, r in enumerate(results):
        if r.is_corrupt:
            continue
        bc = r.fov_dhash.bit_count()
        if 5 <= bc <= 59:
            hval = r.fov_dhash
            for b_i, (shift, mask) in enumerate(DHASH_CHUNK_SPECS):
                buckets[b_i][(hval >> shift) & mask].append(idx)

    sig_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def _get_sig(idx_item: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        sig = sig_cache.get(idx_item)
        if sig is None:
            sig = _build_stage2_signature(results[idx_item].inner_24_rgb)
            sig_cache[idx_item] = sig
        return sig

    # 3. Evaluasi pasangan dalam tiap bucket (vektorisasi NumPy untuk bucket besar)
    for b_map in buckets:
        for idxs in b_map.values():
            n_b = len(idxs)
            if n_b < 2:
                continue

            if n_b <= 64:
                candidate_pairs: list[tuple[int, int, int]] = []
                for i in range(n_b):
                    ia = idxs[i]
                    ha = results[ia].fov_dhash
                    for j in range(i + 1, n_b):
                        ib = idxs[j]
                        pair_key = (ia, ib) if ia < ib else (ib, ia)
                        if pair_key in visited_pairs:
                            continue
                        dist = hamming_distance_64(ha, results[ib].fov_dhash)
                        if dist <= max_hamming:
                            visited_pairs.add(pair_key)
                            candidate_pairs.append((pair_key[0], pair_key[1], dist))
            else:
                # Bucket besar: gunakan operasi XOR + SWAR popcount ter-vektorisasi NumPy
                idx_arr = np.asarray(idxs, dtype=np.int32)
                hash_arr = np.asarray(
                    [results[k].fov_dhash for k in idxs], dtype=np.uint64
                )
                candidate_pairs = []
                for i in range(n_b - 1):
                    ia = int(idx_arr[i])
                    xor_tail = np.bitwise_xor(hash_arr[i], hash_arr[i + 1 :])
                    dists = _popcount_uint64_array(xor_tail)
                    hit_offsets = np.where(dists <= max_hamming)[0]
                    for off in hit_offsets:
                        ib = int(idx_arr[i + 1 + int(off)])
                        pair_key = (ia, ib) if ia < ib else (ib, ia)
                        if pair_key not in visited_pairs:
                            visited_pairs.add(pair_key)
                            candidate_pairs.append(
                                (pair_key[0], pair_key[1], int(dists[int(off)]))
                            )

            # Verifikasi Tahap-2: korelasi gradien kanal Hijau 24x24
            for ia, ib, dist in candidate_pairs:
                if results[ia].sha256 == results[ib].sha256:
                    continue
                is_verified, grad_r, rgb_r, mae = verify_near_duplicate_structure(
                    _get_sig(ia), _get_sig(ib)
                )
                if not is_verified:
                    continue
                is_strict = grad_r >= 0.90 and rgb_r >= 0.97
                kind = "strict_near_dup" if is_strict else "conservative_near_dup"
                _register_edge(
                    VerifiedDupEdge(
                        idx_a=ia,
                        idx_b=ib,
                        match_kind=kind,
                        hamming=dist,
                        grad_r=grad_r,
                        rgb_r=rgb_r,
                        mae=mae,
                    )
                )

    return all_edges, strict_adj, conservative_adj


def deduplicate_clusters_strict(
    candidate_indices: list[int],
    results: list[ImageAuditResult],
    strict_adj: dict[int, list[VerifiedDupEdge]],
    priority_key_fn: Callable[[int], Any],
) -> tuple[list[int], list[dict[str, Any]], list[dict[str, Any]]]:
    """Mendeduplikasi klaster gambar identik/near-duplicate ketat memakai BFS/komponen terhubung.

    Tujuan:
        Menjamin tidak ada salinan ganda dalam satu himpunan kandidat (hanya 1
        wakil deterministik per klaster yang dipertahankan), serta membuang
        seluruh anggota klaster apabila terjadi konflik label kelas SRS.
    Cara Kerja:
        Menelusuri komponen terhubung pada sub-graf ``strict_adj`` yang dibatasi
        pada ``candidate_indices``:
        - Komponen ukuran 1 -> langsung lolos.
        - Komponen ukuran > 1 dengan > 1 nilai ``canonical_srs`` berbeda ->
          seluruh anggota dibuang sebagai konflik label (*ambiguous label*).
        - Komponen ukuran > 1 dengan label seragam -> urutkan berdasarkan
          ``priority_key_fn`` dan pertahankan hanya elemen pertama.
    Alasan Pentingnya di Deep Learning:
        Pada dataset medis gabungan (seperti ``EyePACS-AIROGS`` yang memiliki
        1.999 pasangan near-duplicate internal atau ``OIA-ODIR Training Set``
        yang memiliki foto identik di dua ID pasien berbeda), deduplikasi berbasis
        klaster mencegah pembobotan berlebih pada satu gambar dan mencegah
        kebocoran ke split ``val``.
    Parameter:
        candidate_indices (list[int]): Indeks kandidat gambar yang akan disaring.
        results (list[ImageAuditResult]): Daftar lengkap hasil inspeksi citra.
        strict_adj (dict[int, list[VerifiedDupEdge]]): Graf duplikat ketat.
        priority_key_fn (Callable[[int], Any]): Kunci pengurutan penentu wakil klaster.
    Return:
        tuple: ``(kept_indices, conflict_records, redundant_records)``.
    """
    cand_set = set(candidate_indices)
    visited: set[int] = set()
    kept: list[int] = []
    conflicts: list[dict[str, Any]] = []
    redundants: list[dict[str, Any]] = []

    for start_idx in sorted(candidate_indices, key=priority_key_fn):
        if start_idx in visited:
            continue
        # Telusuri seluruh klaster terhubung di dalam himpunan kandidat
        comp: list[int] = []
        queue = [start_idx]
        visited.add(start_idx)
        while queue:
            curr = queue.pop()
            comp.append(curr)
            for edge in strict_adj.get(curr, ()):
                nxt = edge.idx_b if edge.idx_a == curr else edge.idx_a
                if nxt in cand_set and nxt not in visited:
                    visited.add(nxt)
                    queue.append(nxt)

        if len(comp) == 1:
            kept.append(comp[0])
            continue

        comp_sorted = sorted(comp, key=priority_key_fn)
        distinct_classes = sorted({results[i].meta.canonical_srs for i in comp_sorted})
        if len(distinct_classes) > 1:
            # Konflik label di dalam klaster duplikat -> keluarkan seluruhnya demi kebersihan label
            for idx_drop in comp_sorted:
                conflicts.append(
                    {
                        "filepath": results[idx_drop].meta.rel_path,
                        "class_name": results[idx_drop].meta.canonical_srs,
                        "cluster_classes": distinct_classes,
                        "cluster_size": len(comp_sorted),
                    }
                )
        else:
            winner = comp_sorted[0]
            kept.append(winner)
            for idx_drop in comp_sorted[1:]:
                redundants.append(
                    {
                        "dropped_filepath": results[idx_drop].meta.rel_path,
                        "kept_filepath": results[winner].meta.rel_path,
                        "class_name": results[winner].meta.canonical_srs,
                        "cluster_size": len(comp_sorted),
                    }
                )

    return sorted(kept, key=lambda i: results[i].meta.rel_path), conflicts, redundants


def _find_matching_edge_to_targets(
    idx: int,
    target_set: set[int],
    adj: dict[int, list[VerifiedDupEdge]],
) -> VerifiedDupEdge | None:
    """Mencari satu sisi duplikat (prioritas SHA-256 lalu Hamming terkecil) ke himpunan target."""
    hits: list[VerifiedDupEdge] = []
    for edge in adj.get(idx, ()):
        other = edge.idx_b if edge.idx_a == idx else edge.idx_a
        if other in target_set:
            hits.append(edge)
    if not hits:
        return None
    hits.sort(
        key=lambda e: (
            0 if e.match_kind == "sha256" else (1 if e.match_kind == "strict_near_dup" else 2),
            e.hamming,
            -e.grad_r,
        )
    )
    return hits[0]


def _make_manifest_entry(
    idx: int,
    r: ImageAuditResult,
    split: str,
    source_dataset: str,
    source_subset: str,
    patient_id: str,
    crop_bbox: str = "",
    force_alpha_composite: bool = False,
) -> ManifestEntry:
    """Membentuk objek ``ManifestEntry`` terstandar sesuai kontrak kanonik SRS."""
    cls_name = r.meta.canonical_srs
    needs_alpha = (
        1
        if (force_alpha_composite or "A" in r.mode or r.alpha_has_transparency)
        else 0
    )
    return ManifestEntry(
        filepath=r.meta.rel_path,
        split=split,
        class_name=cls_name,
        class_idx=CANONICAL_CLASS_TO_IDX[cls_name],
        srs_label=CANONICAL_SRS_LABEL_MAP[cls_name],
        source_dataset=source_dataset,
        source_subset=source_subset,
        patient_id=patient_id,
        eye_side=r.meta.eye_side or "",
        crop_bbox=crop_bbox,
        needs_alpha_composite=needs_alpha,
        result_idx=idx,
    )


# =============================================================================
# ATURAN KURASI 1: TULANG PUNGGUNG OIA-ODIR (TEST EMAS & PATIENT-GROUPED TRAIN/VAL)
# =============================================================================
def curate_oia_odir(
    odir_indices: list[int],
    results: list[ImageAuditResult],
    strict_adj: dict[int, list[VerifiedDupEdge]],
    val_ratio: float,
    seed: int,
) -> tuple[list[ManifestEntry], dict[str, Any]]:
    """Mengurasi dataset tulang punggung ``OIA-ODIR`` menjadi ``train``, ``val``, dan ``test`` emas.

    Tujuan:
        Menyusun *hold-out test set* klinis murni dari ``On-site + Off-site Test
        Set`` serta membagi ``Training Set`` menjadi ``train`` (85%) dan ``val``
        (15%) secara *patient-grouped stratified* tanpa kebocoran pasien maupun
        duplikat gambar lintas split.
    Cara Kerja:
        1. Mencatat & mengecualikan komorbiditas, penyakit luar SRS, 5 berkas
           ``non_fundus_meta`` resmi, dan seluruh 16 berkas praproses khusus RS
           (``OIA_ODIR_KNOWN_PREPROCESSED``).
        2. Menetapkan mata ``srs_clean`` pada ``On-site`` + ``Off-site Test Set``
           sebagai ``test`` emas.
        3. Mengecek duplikat ketat (``SHA-256`` + ``grad_r >= 0.90 & rgb_r >= 0.97``)
           antara kandidat ``Training Set`` melawan seluruh 3.000 berkas ``Test
           Set``: salinan di ``Training Set`` dikeluarkan agar ``test`` 100% steril.
        4. Mendeduplikasi duplikat ketat internal ``Training Set`` (agar dua ID
           pasien yang berbagi foto sama tidak terbelah ke ``train`` vs ``val``).
        5. Mengelompokkan mata berdasarkan ``patient_id``, memberi label stratum
           ``(kelas_terlangka_pasien, jumlah_mata_bersih)``, lalu membagi pasien
           dengan ``StratifiedShuffleSplit(test_size=val_ratio, random_state=seed)``.
    Alasan Pentingnya di Deep Learning:
        Memastikan setiap pasangan mata kanan-kiri (OD/OS) dari pasien yang sama
        tidak pernah bocor antara ``train`` dan ``val``, sekaligus menjaga rasio
        kelas minoritas (``GLAUKOMA`` dan ``KATARAK``) tetap proporsional di ``val``.
    Parameter:
        odir_indices (list[int]): Indeks seluruh gambar ``OIA-ODIR`` (10.000 citra).
        results (list[ImageAuditResult]): Hasil inspeksi seluruh citra.
        strict_adj (dict[int, list[VerifiedDupEdge]]): Graf duplikat ketat global.
        val_ratio (float): Proporsi pasien ``Training Set`` untuk ``val`` (default 0.15).
        seed (int): Seed deterministik pembagian pasien (default 42).
    Return:
        tuple[list[ManifestEntry], dict[str, Any]]: Entri manifest ``OIA-ODIR``
        dan rincian log kurasi untuk ``manifest_summary.json``.
    """
    excluded_scope_counts: dict[str, Counter[str]] = defaultdict(Counter)
    identified_non_fundus_5: list[dict[str, str]] = []
    identified_preprocessed_16: list[dict[str, str]] = []

    all_test_split_raw_indices: set[int] = set()
    clean_test_indices: list[int] = []
    clean_train_candidates: list[int] = []

    for idx in odir_indices:
        r = results[idx]
        if r.is_corrupt:
            continue
        sp = r.meta.split
        fname = r.meta.path.name
        if sp in {"On-site Test Set", "Off-site Test Set"}:
            all_test_split_raw_indices.add(idx)

        # Catat eksplisit 5 berkas non-fundus resmi berdasarkan keyword Excel
        if r.meta.label_scope == "non_fundus_meta":
            identified_non_fundus_5.append(
                {
                    "filepath": r.meta.rel_path,
                    "split": sp,
                    "notes": r.meta.meta_notes,
                }
            )

        # Catat eksplisit 16 berkas praproses khusus rumah sakit (Special Explanation PDF poin 3)
        is_known_preproc = fname in OIA_ODIR_KNOWN_PREPROCESSED
        if is_known_preproc:
            identified_preprocessed_16.append(
                {
                    "filename": fname,
                    "filepath": r.meta.rel_path,
                    "split": sp,
                    "label_scope": r.meta.label_scope,
                    "canonical_srs": r.meta.canonical_srs,
                    "notes": r.meta.meta_notes,
                }
            )

        # Filter 1: Hanya mata pure single-label 4 kelas SRS
        if r.meta.label_scope != "srs_clean" or r.meta.canonical_srs not in SRS_CLASSES:
            excluded_scope_counts[sp][r.meta.label_scope] += 1
            continue

        # Filter 2: Kecualikan 16 berkas praproses khusus RS walaupun berlabel srs_clean
        if is_known_preproc:
            excluded_scope_counts[sp]["official_preprocessed_16"] += 1
            continue

        if sp in {"On-site Test Set", "Off-site Test Set"}:
            clean_test_indices.append(idx)
        elif sp == "Training Set":
            clean_train_candidates.append(idx)

    # Filter 3: Sterilisasi kebocoran ketat antara OIA-ODIR Training Set <-> Test Set
    leaked_to_test_records: list[dict[str, Any]] = []
    sterile_train_candidates: list[int] = []
    for idx in clean_train_candidates:
        edge = _find_matching_edge_to_targets(idx, all_test_split_raw_indices, strict_adj)
        if edge is not None:
            other = edge.idx_b if edge.idx_a == idx else edge.idx_a
            leaked_to_test_records.append(
                {
                    "dropped_train_filepath": results[idx].meta.rel_path,
                    "train_class": results[idx].meta.canonical_srs,
                    "matched_test_filepath": results[other].meta.rel_path,
                    "matched_test_split": results[other].meta.split,
                    "matched_test_label": results[other].meta.raw_label,
                    "match_kind": edge.match_kind,
                    "hamming": edge.hamming,
                    "grad_r": round(edge.grad_r, 4),
                    "rgb_r": round(edge.rgb_r, 4),
                    "mae": round(edge.mae, 4),
                }
            )
        else:
            sterile_train_candidates.append(idx)

    # Filter 4: Deduplikasi ketat internal OIA-ODIR Training Set sebelum pembagian train/val
    dedup_train_indices, intra_train_conflicts, intra_train_redundants = (
        deduplicate_clusters_strict(
            sterile_train_candidates,
            results,
            strict_adj,
            priority_key_fn=lambda i: results[i].meta.rel_path,
        )
    )

    # Tahap 5: Pembagian train (85%) / val (15%) secara patient-grouped stratified
    by_patient: dict[str, list[int]] = defaultdict(list)
    for idx in dedup_train_indices:
        pid = results[idx].meta.patient_id
        if not pid:
            raise ValueError(f"OIA-ODIR image kehilangan patient_id: {results[idx].meta.rel_path}")
        by_patient[pid].append(idx)

    sorted_pids = sorted(by_patient.keys(), key=lambda x: (len(x), x))
    raw_strata: list[str] = []
    base_strata: list[str] = []
    for pid in sorted_pids:
        eye_idxs = by_patient[pid]
        rarest_cls = min(
            (results[i].meta.canonical_srs for i in eye_idxs),
            key=lambda c: RARITY_PRIORITY_ORDER[c],
        )
        base_strata.append(rarest_cls)
        raw_strata.append(f"{rarest_cls}_{len(eye_idxs)}")

    # Jika ada sub-stratum yang anggotanya < 2 pasien, gabungkan kembali ke kelas terlangkanya
    stratum_counts = Counter(raw_strata)
    final_strata = [
        raw_s if stratum_counts[raw_s] >= 2 else base_s
        for raw_s, base_s in zip(raw_strata, base_strata)
    ]

    splitter = StratifiedShuffleSplit(
        n_splits=1, test_size=val_ratio, random_state=seed
    )
    pid_arr = np.arange(len(sorted_pids))
    train_p_pos, val_p_pos = next(splitter.split(pid_arr, final_strata))
    val_pid_set = {sorted_pids[int(pos)] for pos in val_p_pos}

    entries: list[ManifestEntry] = []
    for idx in dedup_train_indices:
        r = results[idx]
        pid = str(r.meta.patient_id)
        assigned_split = "val" if pid in val_pid_set else "train"
        entries.append(
            _make_manifest_entry(
                idx=idx,
                r=r,
                split=assigned_split,
                source_dataset="OIA-ODIR",
                source_subset=r.meta.split,
                patient_id=pid,
            )
        )

    for idx in sorted(clean_test_indices, key=lambda i: results[i].meta.rel_path):
        r = results[idx]
        entries.append(
            _make_manifest_entry(
                idx=idx,
                r=r,
                split="test",
                source_dataset="OIA-ODIR",
                source_subset=r.meta.split,
                patient_id=str(r.meta.patient_id),
            )
        )

    missing_preproc_names = sorted(
        OIA_ODIR_KNOWN_PREPROCESSED
        - {item["filename"] for item in identified_preprocessed_16}
    )

    log_info: dict[str, Any] = {
        "total_scanned": len(odir_indices),
        "identified_non_fundus_5_count": len(identified_non_fundus_5),
        "identified_non_fundus_5_files": identified_non_fundus_5,
        "identified_preprocessed_16_count": len(identified_preprocessed_16),
        "identified_preprocessed_16_missing": missing_preproc_names,
        "identified_preprocessed_16_files": sorted(
            identified_preprocessed_16, key=lambda d: d["filepath"]
        ),
        "excluded_by_split_and_reason": {
            sp: dict(cnt) for sp, cnt in sorted(excluded_scope_counts.items())
        },
        "strict_leak_train_to_test_excluded_count": len(leaked_to_test_records),
        "strict_leak_train_to_test_examples": leaked_to_test_records[:15],
        "intra_training_conflict_excluded_count": len(intra_train_conflicts),
        "intra_training_conflict_examples": intra_train_conflicts[:10],
        "intra_training_redundant_excluded_count": len(intra_train_redundants),
        "intra_training_redundant_examples": intra_train_redundants[:10],
        "training_patients_total": len(sorted_pids),
        "train_patients_count": len(train_p_pos),
        "val_patients_count": len(val_p_pos),
        "kept_train_images": sum(1 for e in entries if e.split == "train"),
        "kept_val_images": sum(1 for e in entries if e.split == "val"),
        "kept_test_images": sum(1 for e in entries if e.split == "test"),
    }
    return entries, log_info


# =============================================================================
# ATURAN KURASI 2: SUPLEMEN TRAIN CSDI-MAIN (KATARAK >= 3.0 & NORMAL < 1.0 + BBOX)
# =============================================================================
def curate_csdi(
    csdi_indices: list[int],
    odir_all_set: set[int],
    results: list[ImageAuditResult],
    strict_adj: dict[int, list[VerifiedDupEdge]],
) -> tuple[list[ManifestEntry], dict[str, Any]]:
    """Mengurasi suplemen ``CSDI-main`` khusus untuk split ``train`` dengan ``crop_bbox``.

    Tujuan:
        Menambahkan citra katarak tergradasi pakar (``score >= 3.0``) dan normal
        (``score < 1.0``) ke ``train`` tanpa memodifikasi berkas asli di disk,
        dengan menyimpan koordinat ``fundus_region_x1..y2`` pada kolom ``crop_bbox``.
    Cara Kerja:
        1. Membuang kategori borderline ``Acceptable [1,3)`` (``srs_proxy``).
        2. Mengabaikan ``dataset_split.py`` bawaan CSDI dan menempatkan seluruh
           citra terpilih ke ``train`` agar 8 pasien yang terbelah tidak bocor.
        3. Mengecualikan 6 citra klinis ``.jpg`` yang gagal bersih dari kotak
           putih pasca-crop (``DJD1.jpg``, ``HJX1.jpg``, ``HJX2.jpg``, ``LSH1.jpg``,
           ``LSH2.jpg``, ``NSY1.jpg``).
        4. Menyaring potensi duplikat ketat terhadap ``OIA-ODIR`` serta melakukan
           deduplikasi ketat internal ``CSDI-main``.
    Alasan Pentingnya di Deep Learning:
        Pemotongan *on-the-fly* berbasis ``crop_bbox`` menghapus kotak putih
        penutup nama pasien di pojok kiri-atas foto klinis RS Peking sehingga
        CNN belajar dari kekeruhan lensa retina, bukan artefak kotak putih.
    Parameter:
        csdi_indices (list[int]): Indeks seluruh 187 gambar ``CSDI-main``.
        odir_all_set (set[int]): Himpunan indeks seluruh 10.000 gambar ``OIA-ODIR``.
        results (list[ImageAuditResult]): Hasil inspeksi seluruh citra.
        strict_adj (dict[int, list[VerifiedDupEdge]]): Graf duplikat ketat global.
    Return:
        tuple[list[ManifestEntry], dict[str, Any]]: Entri manifest ``train`` CSDI
        dan rincian kurasi untuk ``manifest_summary.json``.
    """
    excluded_acceptable_borderline = 0
    excluded_white_box_files: list[str] = []
    excluded_odir_overlap: list[dict[str, Any]] = []
    candidates: list[int] = []

    for idx in csdi_indices:
        r = results[idx]
        if r.is_corrupt:
            continue
        fname = r.meta.path.name

        # Kecualikan 6 citra klinis yang menyisakan kotak putih pasca-crop terlebih dahulu
        # agar seluruhnya tercatat eksplisit di summary (termasuk DJD1/NSY1 yang berskor 2.0)
        if fname in CSDI_EXCLUDED_WHITE_BOX_FILES or (
            r.is_single_corner_artifact and r.bbox_crop_clears_artifact is False
        ):
            excluded_white_box_files.append(r.meta.rel_path)
            continue

        # Kecualikan Acceptable [1,3) (label_scope == "srs_proxy")
        if r.meta.label_scope != "srs_clean" or r.meta.canonical_srs not in {"cataract", "normal"}:
            excluded_acceptable_borderline += 1
            continue

        # Cek duplikat ketat terhadap seluruh OIA-ODIR (train, val, test)
        edge_odir = _find_matching_edge_to_targets(idx, odir_all_set, strict_adj)
        if edge_odir is not None:
            other = edge_odir.idx_b if edge_odir.idx_a == idx else edge_odir.idx_a
            excluded_odir_overlap.append(
                {
                    "csdi_filepath": r.meta.rel_path,
                    "odir_filepath": results[other].meta.rel_path,
                    "match_kind": edge_odir.match_kind,
                    "hamming": edge_odir.hamming,
                }
            )
            continue

        candidates.append(idx)

    dedup_indices, intra_conflicts, intra_redundants = deduplicate_clusters_strict(
        candidates,
        results,
        strict_adj,
        priority_key_fn=lambda i: results[i].meta.rel_path,
    )

    entries: list[ManifestEntry] = []
    for idx in dedup_indices:
        r = results[idx]
        bbox_str = ""
        if r.meta.fundus_bbox is not None:
            bx1, by1, bx2, by2 = r.meta.fundus_bbox
            cx1 = max(0, min(r.width - 1, bx1))
            cy1 = max(0, min(r.height - 1, by1))
            cx2 = max(cx1 + 1, min(r.width, bx2))
            cy2 = max(cy1 + 1, min(r.height, by2))
            bbox_str = f"{cx1},{cy1},{cx2},{cy2}"

        pid = r.meta.patient_id or f"CSDI_PUB_{r.meta.path.stem}"
        entries.append(
            _make_manifest_entry(
                idx=idx,
                r=r,
                split="train",
                source_dataset="CSDI-main",
                source_subset=r.meta.sub_source,
                patient_id=pid,
                crop_bbox=bbox_str,
            )
        )

    log_info: dict[str, Any] = {
        "total_scanned": len(csdi_indices),
        "excluded_acceptable_1_to_3_count": excluded_acceptable_borderline,
        "excluded_residual_white_box_count": len(excluded_white_box_files),
        "excluded_residual_white_box_files": sorted(excluded_white_box_files),
        "excluded_odir_strict_overlap_count": len(excluded_odir_overlap),
        "excluded_odir_strict_overlap_files": excluded_odir_overlap,
        "intra_csdi_conflict_excluded_count": len(intra_conflicts),
        "intra_csdi_redundant_excluded_count": len(intra_redundants),
        "kept_train_by_class": dict(Counter(e.class_name for e in entries)),
        "kept_train_total": len(entries),
    }
    return entries, log_info


# =============================================================================
# ATURAN KURASI 3: SUPLEMEN TRAIN GUNAVENKATDODDI-KAGGLE (HANYA HD PNG UNIK)
# =============================================================================
def curate_kaggle_hd_png(
    kaggle_indices: list[int],
    reference_block_set: set[int],
    results: list[ImageAuditResult],
    strict_adj: dict[int, list[VerifiedDupEdge]],
) -> tuple[list[ManifestEntry], dict[str, Any]]:
    """Mengurasi ``gunavenkatdoddi-kaggle`` dengan hanya mengambil HD PNG unik bebas bocor.

    Tujuan:
        Mengambil suplemen ``cataract/*.png`` dan ``glaucoma/*.png`` resolusi
        tinggi yang benar-benar baru (belum ada di ``CSDI-main``, ``OIA-ODIR``,
        maupun ``FD3611``) dan membuang 100% sub-sumber pemicu *shortcut learning*.
    Cara Kerja:
        1. Membuang seluruh ``odir_style_jpg``, ``kaggle_offline_aug_jpg``
           (``256x256``), dan ``eyepacs_dr_jpeg``.
        2. Memeriksa setiap ``hd_png_source`` terhadap ``reference_block_set``
           (gabungan seluruh berkas ``CSDI-main``, ``OIA-ODIR``, dan ``FD3611``)
           memakai ``strict_adj`` (``SHA-256`` + ``grad_r >= 0.90 & rgb_r >= 0.97``).
           Langkah ini otomatis menyaring 91 overlap SHA-256 CSDI (termasuk 11
           citra ``cataract_*.png`` yang di CSDI berskor ``< 3.0``) dan 2
           near-duplicate CSDI.
        3. Mendeduplikasi internal sisa HD PNG sebelum dimasukkan ke ``train``.
    Alasan Pentingnya di Deep Learning:
        Mencegah kebocoran ribuan foto ``OIA-ODIR`` yang di-*resize* ``512x512``
        di Kaggle, mencegah *resolution shortcut* ``256x256``, serta mencegah
        masuknya kembali 11 foto ``cataract_*.png`` borderline (``score < 3.0``).
    Parameter:
        kaggle_indices (list[int]): Indeks seluruh 4.217 citra Kaggle.
        reference_block_set (set[int]): Seluruh indeks ``CSDI + OIA-ODIR + FD3611``.
        results (list[ImageAuditResult]): Hasil inspeksi seluruh citra.
        strict_adj (dict[int, list[VerifiedDupEdge]]): Graf duplikat ketat global.
    Return:
        tuple[list[ManifestEntry], dict[str, Any]]: Entri manifest ``train`` PNG
        unik Kaggle dan rincian penyaringan.
    """
    excluded_sub_sources: Counter[str] = Counter()
    overlap_by_kind_and_ds: Counter[str] = Counter()
    overlap_examples: list[dict[str, Any]] = []
    candidates: list[int] = []

    for idx in kaggle_indices:
        r = results[idx]
        if r.is_corrupt:
            continue
        if r.meta.sub_source != "hd_png_source" or r.meta.canonical_srs not in {
            "cataract",
            "glaucoma",
        }:
            excluded_sub_sources[r.meta.sub_source] += 1
            continue

        edge = _find_matching_edge_to_targets(idx, reference_block_set, strict_adj)
        if edge is not None:
            other = edge.idx_b if edge.idx_a == idx else edge.idx_a
            other_ds = results[other].meta.dataset_name
            overlap_by_kind_and_ds[f"{edge.match_kind}_vs_{other_ds}"] += 1
            if len(overlap_examples) < 12:
                overlap_examples.append(
                    {
                        "kaggle_filepath": r.meta.rel_path,
                        "matched_dataset": other_ds,
                        "matched_filepath": results[other].meta.rel_path,
                        "matched_label": results[other].meta.raw_label,
                        "match_kind": edge.match_kind,
                        "hamming": edge.hamming,
                        "grad_r": round(edge.grad_r, 4),
                        "rgb_r": round(edge.rgb_r, 4),
                    }
                )
            continue

        candidates.append(idx)

    dedup_indices, intra_conflicts, intra_redundants = deduplicate_clusters_strict(
        candidates,
        results,
        strict_adj,
        priority_key_fn=lambda i: results[i].meta.rel_path,
    )

    entries = [
        _make_manifest_entry(
            idx=idx,
            r=results[idx],
            split="train",
            source_dataset="gunavenkatdoddi-kaggle",
            source_subset="hd_png_source",
            patient_id=f"KAGGLE_PNG_{results[idx].meta.path.stem}",
        )
        for idx in dedup_indices
    ]

    log_info: dict[str, Any] = {
        "total_scanned": len(kaggle_indices),
        "excluded_non_hd_png_subsources": dict(excluded_sub_sources),
        "hd_png_overlap_excluded_breakdown": dict(overlap_by_kind_and_ds),
        "hd_png_overlap_examples": overlap_examples,
        "intra_png_conflict_excluded_count": len(intra_conflicts),
        "intra_png_redundant_excluded_count": len(intra_redundants),
        "kept_train_by_class": dict(Counter(e.class_name for e in entries)),
        "kept_train_total": len(entries),
    }
    return entries, log_info


# =============================================================================
# ATURAN KURASI 4: SUPLEMEN TRAIN FD3611 (DR + NORMAL CAPPED BY PATIENT-ID)
# =============================================================================
def curate_fd3611(
    fd_indices: list[int],
    external_block_set: set[int],
    results: list[ImageAuditResult],
    strict_adj: dict[int, list[VerifiedDupEdge]],
    normal_cap: int,
    seed: int,
) -> tuple[list[ManifestEntry], dict[str, Any]]:
    """Mengurasi suplemen ``FD3611`` (``DR`` penuh + ``Normal`` *capped* berbasis ``PatientID``).

    Tujuan:
        Menambahkan citra ``Diabetic_Retinopathy`` dan ``Normal`` berkualitas
        tinggi dari ``FD3611`` yang 100% terverifikasi cocok dengan CSV resmi,
        bebas duplikat lintas folder, serta ditandai ``needs_alpha_composite=1``.
    Cara Kerja:
        1. Hanya memilih folder ``Diabetic_Retinopathy`` dan ``Normal`` yang
           labelnya cocok dengan ``fd3611_master_metadata.csv`` (mengabaikan
           ``Media_Hazy``, ``Optic_Disc_Disorder``, ``Myopic_Retinopathy``, dan
           seluruh baris ``csv_mismatch``).
        2. Membuang berkas yang memiliki duplikat ketat terhadap folder kelas
           lain di ``FD3611`` (seperti ``196920_left.png`` yang muncul ganda di
           ``Normal`` dan ``Optic_Disc_Disorder``) maupun terhadap dataset luar.
        3. Mengambil seluruh ``DR`` bersih, lalu melakukan *patient-grouped
           deterministic sampling* (``seed=42``) pada ``Normal`` hingga tepat
           ``normal_cap`` (``400``) tanpa membelah pasangan mata satu ``PatientID``.
    Alasan Pentingnya di Deep Learning:
        Seluruh berkas PNG ``FD3611`` berformat ``RGBA`` transparan; menandai
        ``needs_alpha_composite=1`` memastikan DataLoader selalu menempelkan
        citra di atas latar hitam ``(0, 0, 0)`` secara konsisten.
    Parameter:
        fd_indices (list[int]): Indeks seluruh 3.611 gambar ``FD3611``.
        external_block_set (set[int]): Indeks ``OIA-ODIR + CSDI + Kaggle PNG``.
        results (list[ImageAuditResult]): Hasil inspeksi seluruh citra.
        strict_adj (dict[int, list[VerifiedDupEdge]]): Graf duplikat ketat global.
        normal_cap (int): Batas maksimum jumlah citra ``Normal`` FD3611 (default 400).
        seed (int): Seed pengacakan ``PatientID`` deterministik (default 42).
    Return:
        tuple[list[ManifestEntry], dict[str, Any]]: Entri manifest ``train``
        FD3611 dan log rincian kurasi.
    """
    fd_all_set = set(fd_indices)
    excluded_folder_counts: Counter[str] = Counter()
    excluded_csv_mismatch_counts: Counter[str] = Counter()
    excluded_cross_folder_dups: list[dict[str, Any]] = []
    excluded_external_dups: list[dict[str, Any]] = []
    candidates: list[int] = []

    for idx in fd_indices:
        r = results[idx]
        if r.is_corrupt:
            continue
        folder = r.meta.raw_label
        if folder not in {"Diabetic_Retinopathy", "Normal"}:
            excluded_folder_counts[folder] += 1
            continue
        if r.meta.meta_notes.startswith("csv_mismatch:"):
            excluded_csv_mismatch_counts[folder] += 1
            continue

        # Cek duplikat ketat lintas folder di seluruh FD3611 (mis. Normal vs Optic_Disc_Disorder)
        cross_folder_hit: VerifiedDupEdge | None = None
        for edge in strict_adj.get(idx, ()):
            other = edge.idx_b if edge.idx_a == idx else edge.idx_a
            if other in fd_all_set and results[other].meta.raw_label != folder:
                cross_folder_hit = edge
                break
        if cross_folder_hit is not None:
            other = (
                cross_folder_hit.idx_b
                if cross_folder_hit.idx_a == idx
                else cross_folder_hit.idx_a
            )
            excluded_cross_folder_dups.append(
                {
                    "filepath": r.meta.rel_path,
                    "folder": folder,
                    "conflicting_filepath": results[other].meta.rel_path,
                    "conflicting_folder": results[other].meta.raw_label,
                    "match_kind": cross_folder_hit.match_kind,
                }
            )
            continue

        # Cek duplikat ketat terhadap dataset eksternal
        ext_edge = _find_matching_edge_to_targets(idx, external_block_set, strict_adj)
        if ext_edge is not None:
            other = ext_edge.idx_b if ext_edge.idx_a == idx else ext_edge.idx_a
            excluded_external_dups.append(
                {
                    "filepath": r.meta.rel_path,
                    "matched_filepath": results[other].meta.rel_path,
                    "match_kind": ext_edge.match_kind,
                }
            )
            continue

        candidates.append(idx)

    dedup_indices, intra_conflicts, intra_redundants = deduplicate_clusters_strict(
        candidates,
        results,
        strict_adj,
        priority_key_fn=lambda i: results[i].meta.rel_path,
    )

    dr_indices = [
        i for i in dedup_indices if results[i].meta.canonical_srs == "diabetic_retinopathy"
    ]
    normal_pool = [
        i for i in dedup_indices if results[i].meta.canonical_srs == "normal"
    ]

    # Patient-grouped deterministic sampling untuk Normal hingga normal_cap (tanpa belah pasangan mata)
    normal_by_pid: dict[str, list[int]] = defaultdict(list)
    for idx in normal_pool:
        pid = results[idx].meta.patient_id or f"FD_SINGLE_{results[idx].meta.path.stem}"
        normal_by_pid[pid].append(idx)

    shuffled_pids = sorted(normal_by_pid.keys(), key=lambda x: (len(x), x))
    rng = random.Random(seed)
    rng.shuffle(shuffled_pids)

    selected_normal_indices: list[int] = []
    selected_normal_pids = 0
    if normal_cap >= len(normal_pool):
        selected_normal_indices = list(normal_pool)
        selected_normal_pids = len(shuffled_pids)
    elif normal_cap > 0:
        for pid in shuffled_pids:
            eyes = normal_by_pid[pid]
            if len(selected_normal_indices) + len(eyes) <= normal_cap:
                selected_normal_indices.extend(eyes)
                selected_normal_pids += 1
                if len(selected_normal_indices) == normal_cap:
                    break

    kept_all = sorted(
        dr_indices + selected_normal_indices,
        key=lambda i: results[i].meta.rel_path,
    )
    entries = [
        _make_manifest_entry(
            idx=idx,
            r=results[idx],
            split="train",
            source_dataset="FD3611",
            source_subset=results[idx].meta.raw_label,
            patient_id=str(
                results[idx].meta.patient_id
                or f"FD_SINGLE_{results[idx].meta.path.stem}"
            ),
            force_alpha_composite=True,
        )
        for idx in kept_all
    ]

    log_info: dict[str, Any] = {
        "total_scanned": len(fd_indices),
        "excluded_non_target_folders": dict(excluded_folder_counts),
        "excluded_csv_mismatch_by_folder": dict(excluded_csv_mismatch_counts),
        "excluded_cross_folder_duplicates_count": len(excluded_cross_folder_dups),
        "excluded_cross_folder_duplicates_files": excluded_cross_folder_dups,
        "excluded_external_duplicates_count": len(excluded_external_dups),
        "intra_fd3611_conflict_excluded_count": len(intra_conflicts),
        "intra_fd3611_redundant_excluded_count": len(intra_redundants),
        "eligible_clean_dr_count": len(dr_indices),
        "eligible_clean_normal_count": len(normal_pool),
        "eligible_clean_normal_patients": len(normal_by_pid),
        "sampled_normal_patients": selected_normal_pids,
        "sampled_normal_images": len(selected_normal_indices),
        "kept_train_by_class": dict(Counter(e.class_name for e in entries)),
        "kept_train_total": len(entries),
    }
    return entries, log_info


# =============================================================================
# ATURAN KURASI 5: SUPLEMEN TRAIN EYEPACS-AIROGS-LIGHT-V2 (RG CAPPED, 0% NRG)
# =============================================================================
def curate_airogs_rg(
    airogs_indices: list[int],
    external_all_set: set[int],
    results: list[ImageAuditResult],
    strict_adj: dict[int, list[VerifiedDupEdge]],
    conservative_adj: dict[int, list[VerifiedDupEdge]],
    rg_cap: int,
    seed: int,
) -> tuple[list[ManifestEntry], dict[str, Any]]:
    """Mengurasi ``EyePACS-AIROGS-light-V2`` (100% eksklusi ``NRG``, *capped* ``RG`` bersih).

    Tujuan:
        Memperkuat kelas minoritas ``GLAUKOMA`` di ``train`` menggunakan sampel
        ``RG`` (*Referable Glaucoma*) yang bebas konflik label ``NRG``, bebas
        kebocoran terhadap ``OIA-ODIR``/``Kaggle``/``FD3611``/``CSDI``, bebas
        duplikat internal, dan dibatasi sebesar ``rg_cap`` (``600``) agar tidak
        memicu *camera/domain shortcut*.
    Cara Kerja:
        1. Mengecualikan 100% berkas ``NRG`` (4.770 citra).
        2. Membuang berkas ``RG`` yang memiliki kemiripan near-duplicate ketat
           terhadap ``NRG`` (konflik label internal AIROGS).
        3. Membuang berkas ``RG`` yang terdeteksi beririsan dengan dataset luar
           memakai ``conservative_adj`` (mencakup baik kriteria ketat maupun 14
           pasangan konservatif terhadap ``OIA-ODIR Test Set``).
        4. Mendeduplikasi klaster internal ``RG`` sehingga hanya 1 wakil per
           klaster (prioritas split ``train > validation > test``) yang tersisa.
        5. Melakukan sampling deterministik (``seed=42``) sebanyak ``rg_cap``
           secara seimbang ``50:50`` antara ``EyePACS-DEV`` dan ``EyePACS-TRAIN``.
    Alasan Pentingnya di Deep Learning:
        Menuangkan ribuan foto ``RG`` dari satu domain ``512x512`` EyePACS akan
        membuat >90% kelas ``GLAUKOMA`` didominasi satu karakteristik kamera.
        *Capped balanced sampling* menjaga keseimbangan lintas domain kamera.
    Parameter:
        airogs_indices (list[int]): Indeks seluruh 9.540 gambar AIROGS.
        external_all_set (set[int]): Indeks seluruh gambar di 4 dataset lainnya.
        results (list[ImageAuditResult]): Hasil inspeksi seluruh citra.
        strict_adj (dict[int, list[VerifiedDupEdge]]): Graf duplikat ketat global.
        conservative_adj (dict[int, list[VerifiedDupEdge]]): Graf duplikat konservatif.
        rg_cap (int): Jumlah maksimum citra ``RG`` yang diambil ke ``train`` (default 600).
        seed (int): Seed sampling deterministik (default 42).
    Return:
        tuple[list[ManifestEntry], dict[str, Any]]: Entri manifest ``train``
        AIROGS ``RG`` dan rincian kurasi.
    """
    nrg_set = {
        idx
        for idx in airogs_indices
        if not results[idx].is_corrupt and results[idx].meta.raw_label == "NRG"
    }
    rg_raw = [
        idx
        for idx in airogs_indices
        if not results[idx].is_corrupt and results[idx].meta.raw_label == "RG"
    ]

    excluded_nrg_conflict: list[dict[str, Any]] = []
    excluded_external_overlap: list[dict[str, Any]] = []
    excluded_external_by_ds: Counter[str] = Counter()
    clean_rg_candidates: list[int] = []

    for idx in rg_raw:
        r = results[idx]
        # (a) Konflik label near-duplicate ketat terhadap NRG
        nrg_edge = _find_matching_edge_to_targets(idx, nrg_set, strict_adj)
        if nrg_edge is not None:
            other = nrg_edge.idx_b if nrg_edge.idx_a == idx else nrg_edge.idx_a
            excluded_nrg_conflict.append(
                {
                    "rg_filepath": r.meta.rel_path,
                    "nrg_filepath": results[other].meta.rel_path,
                    "match_kind": nrg_edge.match_kind,
                    "hamming": nrg_edge.hamming,
                    "grad_r": round(nrg_edge.grad_r, 4),
                    "rgb_r": round(nrg_edge.rgb_r, 4),
                }
            )
            continue

        # (b) Irisan/kebocoran konservatif terhadap OIA-ODIR, Kaggle, FD3611, dan CSDI
        ext_edge = _find_matching_edge_to_targets(idx, external_all_set, conservative_adj)
        if ext_edge is not None:
            other = ext_edge.idx_b if ext_edge.idx_a == idx else ext_edge.idx_a
            other_ds = f"{results[other].meta.dataset_name}[{results[other].meta.split}]"
            excluded_external_by_ds[other_ds] += 1
            excluded_external_overlap.append(
                {
                    "rg_filepath": r.meta.rel_path,
                    "matched_dataset_split": other_ds,
                    "matched_filepath": results[other].meta.rel_path,
                    "match_kind": ext_edge.match_kind,
                    "hamming": ext_edge.hamming,
                    "grad_r": round(ext_edge.grad_r, 4),
                    "rgb_r": round(ext_edge.rgb_r, 4),
                    "mae": round(ext_edge.mae, 4),
                }
            )
            continue

        clean_rg_candidates.append(idx)

    # (c) Deduplikasi internal klaster RG ketat (prioritas split train > validation > test)
    split_rank = {"train": 0, "validation": 1, "test": 2}
    dedup_rg_indices, _rg_conflicts, rg_redundants = deduplicate_clusters_strict(
        clean_rg_candidates,
        results,
        strict_adj,
        priority_key_fn=lambda i: (
            split_rank.get(results[i].meta.split, 9),
            results[i].meta.rel_path,
        ),
    )

    # (d) Sampling deterministik seimbang 50:50 antara EyePACS-DEV dan EyePACS-TRAIN
    by_subsource: dict[str, list[int]] = defaultdict(list)
    for idx in dedup_rg_indices:
        by_subsource[results[idx].meta.sub_source].append(idx)

    dev_pool = sorted(by_subsource.get("EyePACS-DEV", []), key=lambda i: results[i].meta.rel_path)
    train_pool = sorted(
        by_subsource.get("EyePACS-TRAIN", []), key=lambda i: results[i].meta.rel_path
    )
    other_pool = sorted(
        [
            i
            for sub, lst in by_subsource.items()
            if sub not in {"EyePACS-DEV", "EyePACS-TRAIN"}
            for i in lst
        ],
        key=lambda i: results[i].meta.rel_path,
    )

    rng_dev = random.Random(seed)
    rng_train = random.Random(seed + 1)
    rng_dev.shuffle(dev_pool)
    rng_train.shuffle(train_pool)

    if rg_cap >= len(dedup_rg_indices):
        sampled_rg = list(dedup_rg_indices)
    elif rg_cap <= 0:
        sampled_rg = []
    else:
        half_target = rg_cap // 2
        take_dev = min(len(dev_pool), half_target)
        take_train = min(len(train_pool), rg_cap - take_dev)
        sampled_rg = dev_pool[:take_dev] + train_pool[:take_train]

        # Jika salah satu sub-sumber kurang dari setengah kuota, penuhi sisa dari sub-sumber lain
        rem = rg_cap - len(sampled_rg)
        if rem > 0 and len(dev_pool) > take_dev:
            extra_dev = dev_pool[take_dev : take_dev + rem]
            sampled_rg.extend(extra_dev)
            rem = rg_cap - len(sampled_rg)
        if rem > 0 and len(train_pool) > take_train:
            extra_tr = train_pool[take_train : take_train + rem]
            sampled_rg.extend(extra_tr)
            rem = rg_cap - len(sampled_rg)
        if rem > 0 and other_pool:
            sampled_rg.extend(other_pool[:rem])

    sampled_rg.sort(key=lambda i: results[i].meta.rel_path)
    entries = [
        _make_manifest_entry(
            idx=idx,
            r=results[idx],
            split="train",
            source_dataset="EyePACS-AIROGS-light-V2",
            source_subset=results[idx].meta.sub_source,
            patient_id=f"AIROGS_{results[idx].meta.path.stem}",
        )
        for idx in sampled_rg
    ]

    log_info: dict[str, Any] = {
        "total_scanned": len(airogs_indices),
        "excluded_nrg_total": len(nrg_set),
        "rg_raw_total": len(rg_raw),
        "excluded_rg_vs_nrg_strict_conflict_count": len(excluded_nrg_conflict),
        "excluded_rg_vs_nrg_examples": excluded_nrg_conflict[:10],
        "excluded_rg_vs_external_conservative_count": len(excluded_external_overlap),
        "excluded_rg_vs_external_by_dataset_split": dict(excluded_external_by_ds),
        "excluded_rg_vs_external_examples": excluded_external_overlap[:12],
        "excluded_rg_internal_redundant_count": len(rg_redundants),
        "eligible_unique_clean_rg_pool": len(dedup_rg_indices),
        "eligible_pool_by_subsource": {k: len(v) for k, v in sorted(by_subsource.items())},
        "sampled_rg_by_subsource": dict(Counter(e.source_subset for e in entries)),
        "kept_train_total": len(entries),
    }
    return entries, log_info


# =============================================================================
# STATISTIK RGB PASCA-CROP & BOBOT KELAS CROSS-ENTROPY
# =============================================================================
def _compute_cropped_224_rgb_sums(
    img_path: Path,
    crop_bbox: str,
    needs_alpha_composite: int,
) -> tuple[tuple[float, float, float], tuple[float, float, float], int]:
    """Menghitung ulang ``sum(RGB)`` dan ``sum(RGB^2)`` pasca-crop ``crop_bbox`` pada 224x224.

    Tujuan:
        Memastikan konstanta normalisasi ``mean`` dan ``std`` RGB split ``train``
        dihitung dari piksel retina **setelah** kotak putih anonimisasi CSDI
        dipotong, persis seperti yang akan dilihat model saat training.
    Cara Kerja:
        Membuka berkas secara *read-only*, mengompositkan di atas kanvas hitam
        bila ``needs_alpha_composite == 1``, memotong ``(x1, y1, x2, y2)``,
        mengubah ukuran ke ``224x224`` (``BILINEAR``), lalu mengakumulasi jumlah
        dan jumlah kuadrat piksel berskala ``[0.0, 1.0]``.
    Alasan Pentingnya di Deep Learning:
        Bila kotak putih pojok CSDI ikut dihitung ke dalam rata-rata warna
        ``train``, estimasi ``mean`` kanal Biru dan Hijau akan sedikit tergeser.
    Parameter:
        img_path (Path): Path berkas gambar di disk.
        crop_bbox (str): String koordinat ``"x1,y1,x2,y2"``.
        needs_alpha_composite (int): ``1`` jika mode RGBA/transparan, ``0`` jika RGB.
    Return:
        tuple: ``(rgb_sum, rgb_sq_sum, pixel_count)``.
    """
    x1_s, y1_s, x2_s, y2_s = crop_bbox.split(",")
    box = (int(x1_s), int(y1_s), int(x2_s), int(y2_s))
    with Image.open(img_path) as img:
        if needs_alpha_composite == 1 or "A" in img.mode:
            rgba = img.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
            rgb = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            rgb = img.convert("RGB")
        cropped = rgb.crop(box).resize(
            (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), Image.Resampling.BILINEAR
        )
        arr = np.asarray(cropped, dtype=np.float64) / 255.0
        s1 = tuple(float(v) for v in arr.sum(axis=(0, 1)))
        s2 = tuple(float(v) for v in (arr * arr).sum(axis=(0, 1)))
        return s1, s2, MODEL_INPUT_SIZE * MODEL_INPUT_SIZE  # type: ignore[return-value]


def compute_train_rgb_and_class_weights(
    entries: list[ManifestEntry],
    results: list[ImageAuditResult],
    workspace_root: Path,
) -> dict[str, Any]:
    """Menghitung statistik RGB ``train`` eksak serta bobot kelas ``CrossEntropyLoss``.

    Tujuan:
        Menyediakan vektor ``mean``, ``std`` RGB split ``train`` (keseluruhan
        maupun per kelas) dan vektor ``class_weight`` berurutan ``idx 0..3``
        untuk konfigurasi fungsi *loss* pelatihan MobileNetV2 dan ResNet-50.
    Cara Kerja:
        1. Mengakumulasi ``sum(RGB)`` dan ``sum(RGB^2)`` seluruh baris ``train``
           (menggunakan hasil ``ImageAuditResult`` untuk citra tanpa ``crop_bbox``
           dan ``_compute_cropped_224_rgb_sums()`` untuk citra ber-``crop_bbox``).
        2. Menghitung ``class_weight`` *balanced inverse frequency* standar:
           ``w_c = N_train / (K * N_train_c)`` dengan ``K = 4``, serta referensi
           bobot diperhalus ``sqrt_balanced`` (rata-rata ternormalisasi ke 1.0).
    Alasan Pentingnya di Deep Learning:
        Meskipun kelas minoritas di ``train`` telah diperkuat oleh suplemen,
        distribusi masih memiliki *imbalance ratio* ~8:1 sehingga pembobotan
        ``CrossEntropyLoss`` penting agar gradien tidak didominasi kelas ``NORMAL``.
    Parameter:
        entries (list[ManifestEntry]): Seluruh baris manifest final.
        results (list[ImageAuditResult]): Hasil inspeksi citra awal.
        workspace_root (Path): Root proyek untuk membaca citra ber-``crop_bbox``.
    Return:
        dict[str, Any]: Statistik RGB ``train`` dan rekomendasi ``class_weight``.
    """
    train_entries = [e for e in entries if e.split == "train"]
    overall_sum = np.zeros(3, dtype=np.float64)
    overall_sq = np.zeros(3, dtype=np.float64)
    overall_px = 0

    per_cls_sum: dict[str, np.ndarray] = {
        c: np.zeros(3, dtype=np.float64) for c in SRS_CLASSES
    }
    per_cls_sq: dict[str, np.ndarray] = {
        c: np.zeros(3, dtype=np.float64) for c in SRS_CLASSES
    }
    per_cls_px: Counter[str] = Counter()
    train_cls_counts: Counter[str] = Counter()

    for e in train_entries:
        train_cls_counts[e.class_name] += 1
        if e.crop_bbox:
            s1, s2, px = _compute_cropped_224_rgb_sums(
                workspace_root / e.filepath, e.crop_bbox, e.needs_alpha_composite
            )
        else:
            r = results[e.result_idx]
            s1, s2, px = r.rgb_sum, r.rgb_sq_sum, r.pixel_count

        v1 = np.asarray(s1, dtype=np.float64)
        v2 = np.asarray(s2, dtype=np.float64)
        overall_sum += v1
        overall_sq += v2
        overall_px += px
        per_cls_sum[e.class_name] += v1
        per_cls_sq[e.class_name] += v2
        per_cls_px[e.class_name] += px

    def _finalize_rgb(s1_arr: np.ndarray, s2_arr: np.ndarray, n_px: int) -> dict[str, list[float]]:
        if n_px <= 0:
            return {"mean": [0.0, 0.0, 0.0], "std": [0.0, 0.0, 0.0]}
        mean_v = s1_arr / float(n_px)
        var_v = np.maximum(0.0, (s2_arr / float(n_px)) - (mean_v * mean_v))
        std_v = np.sqrt(var_v)
        return {
            "mean": [round(float(x), 6) for x in mean_v],
            "std": [round(float(x), 6) for x in std_v],
        }

    idx_to_cls = {idx: cls for cls, idx in CANONICAL_CLASS_TO_IDX.items()}
    n_train = len(train_entries)
    n_classes = len(CANONICAL_CLASS_TO_IDX)

    balanced_weights: list[float] = []
    for idx in range(n_classes):
        cls_name = idx_to_cls[idx]
        cnt = train_cls_counts[cls_name]
        w = n_train / float(n_classes * cnt) if cnt > 0 else 0.0
        balanced_weights.append(round(w, 6))

    raw_sqrt = [math.sqrt(w) for w in balanced_weights]
    mean_sqrt = sum(raw_sqrt) / float(max(1, len(raw_sqrt)))
    sqrt_weights = [round(w / mean_sqrt, 6) for w in raw_sqrt]

    return {
        "train_rgb_overall": _finalize_rgb(overall_sum, overall_sq, overall_px),
        "train_rgb_per_class": {
            c: _finalize_rgb(per_cls_sum[c], per_cls_sq[c], per_cls_px[c])
            for c in SRS_CLASSES
        },
        "imagenet_reference_rgb": {
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "class_weight_order": [idx_to_cls[i] for i in range(n_classes)],
        "srs_label_order": [
            CANONICAL_SRS_LABEL_MAP[idx_to_cls[i]] for i in range(n_classes)
        ],
        "cross_entropy_balanced_weights": balanced_weights,
        "cross_entropy_balanced_by_class": {
            idx_to_cls[i]: balanced_weights[i] for i in range(n_classes)
        },
        "cross_entropy_sqrt_smoothed_weights": sqrt_weights,
    }


# =============================================================================
# VERIFIKASI OTOMATIS (6 SANITY ASSERTIONS WAJIB)
# =============================================================================
def _load_backend_and_db_contracts(
    workspace_root: Path,
) -> tuple[dict[str, int], dict[str, str], set[str]]:
    """Membaca kontrak label langsung dari ``ai_service.py`` dan ``db/init.sql`` (read-only).

    Tujuan:
        Memvalidasi secara otomatis bahwa konstanta label pada manifest 100%
        identik dengan kode backend produksi dan constraint tabel PostgreSQL.
    Cara Kerja:
        Mem-parsing ``backend/app/services/ai_service.py`` menggunakan ``ast``
        untuk mengekstrak literal ``DEFAULT_CLASS_TO_IDX`` dan
        ``DEFAULT_SRS_LABEL_MAP``, serta membaca ``CHECK (kelas_prediksi IN (...))``
        dari ``db/init.sql`` memakai ekspresi reguler.
    Alasan Pentingnya di Deep Learning:
        Salah urutan indeks kelas (misal tertukar antara ``DR`` dan ``GLAUKOMA``)
        akan menyebabkan model memprediksi penyakit yang salah di produksi
        meskipun akurasi saat training tinggi.
    Parameter:
        workspace_root (Path): Root repositori proyek.
    Return:
        tuple: ``(backend_class_to_idx, backend_srs_map, db_allowed_labels)``.
    """
    ai_service_path = workspace_root / "backend" / "app" / "services" / "ai_service.py"
    init_sql_path = workspace_root / "db" / "init.sql"

    backend_c2i = dict(CANONICAL_CLASS_TO_IDX)
    backend_smap = dict(CANONICAL_SRS_LABEL_MAP)
    if ai_service_path.is_file():
        tree = ast.parse(ai_service_path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "DEFAULT_CLASS_TO_IDX":
                        backend_c2i = dict(ast.literal_eval(node.value))
                    elif isinstance(target, ast.Name) and target.id == "DEFAULT_SRS_LABEL_MAP":
                        backend_smap = dict(ast.literal_eval(node.value))

    db_labels = set(CANONICAL_SRS_LABEL_MAP.values())
    if init_sql_path.is_file():
        sql_text = init_sql_path.read_text(encoding="utf-8")
        m = re.search(r"kelas_prediksi\s+[^\n]*?CHECK\s*\(\s*kelas_prediksi\s+IN\s*\(([^)]+)\)", sql_text)
        if m:
            db_labels = {
                tok.strip().strip("'\"")
                for tok in m.group(1).split(",")
                if tok.strip()
            }

    return backend_c2i, backend_smap, db_labels


def run_manifest_sanity_checks(
    csv_path: Path,
    results: list[ImageAuditResult],
    strict_adj: dict[int, list[VerifiedDupEdge]],
    workspace_root: Path,
) -> dict[str, Any]:
    """Menjalankan 6 assert/sanity checks wajib langsung pada berkas CSV yang ditulis.

    Tujuan:
        Membuktikan secara programatik bahwa ``dataset_manifest.csv`` bebas file
        hilang, bebas duplikasi path, bebas kebocoran ``patient_id`` lintas split,
        bebas duplikat SHA-256 lintas split, dan 100% patuh kontrak backend/DB.
    Cara Kerja:
        Membaca kembali ``dataset_manifest.csv`` dari disk menggunakan ``csv.DictReader``,
        menjalankan 6 pengujian dengan ``assert``, serta memeriksa ada tidaknya
        near-duplicate ketat lintas ``train / val / test``.
    Alasan Pentingnya di Deep Learning:
        Bertindak sebagai *automated quality gate* sebelum eksperimen pelatihan
        berjam-jam dijalankan pada GPU.
    Parameter:
        csv_path (Path): Lokasi berkas ``dataset_manifest.csv`` yang telah disimpan.
        results (list[ImageAuditResult]): Hasil inspeksi citra (untuk lookup SHA-256).
        strict_adj (dict[int, list[VerifiedDupEdge]]): Graf near-duplicate ketat.
        workspace_root (Path): Root proyek untuk memverifikasi eksistensi file.
    Return:
        dict[str, Any]: Status kelulusan dan detail angka tiap sanity check.
    """
    rel_to_idx = {r.meta.rel_path: i for i, r in enumerate(results)}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = tuple(reader.fieldnames or ())
        assert fieldnames == MANIFEST_COLUMNS, (
            f"Kolom CSV tidak sesuai skema! Ditemukan={fieldnames}, Wajib={MANIFEST_COLUMNS}"
        )
        rows = list(reader)

    assert len(rows) > 0, "dataset_manifest.csv kosong!"

    # Assert 1: Seluruh filepath benar-benar ada di disk (0 missing) & memakai POSIX '/'
    missing_files = [
        row["filepath"]
        for row in rows
        if "\\" in row["filepath"] or not (workspace_root / row["filepath"]).is_file()
    ]
    assert len(missing_files) == 0, (
        f"ASSERT 1 GAGAL: Ditemukan {len(missing_files)} filepath hilang/non-POSIX: {missing_files[:5]}"
    )

    # Assert 2: 0 duplikat filepath di CSV
    fp_counts = Counter(row["filepath"] for row in rows)
    dup_fps = [fp for fp, cnt in fp_counts.items() if cnt > 1]
    assert len(dup_fps) == 0, (
        f"ASSERT 2 GAGAL: Ditemukan {len(dup_fps)} duplikat filepath: {dup_fps[:5]}"
    )

    # Assert 3: 0 tumpang tindih (source_dataset, patient_id) antara train, val, dan test
    pids_by_split: dict[str, set[tuple[str, str]]] = {
        "train": set(),
        "val": set(),
        "test": set(),
    }
    empty_pids = 0
    for row in rows:
        sp = row["split"]
        assert sp in pids_by_split, f"Split tidak dikenal pada CSV: {sp}"
        pid = row["patient_id"].strip()
        if not pid:
            empty_pids += 1
        pids_by_split[sp].add((row["source_dataset"], pid))

    assert empty_pids == 0, f"ASSERT 3 GAGAL: Terdapat {empty_pids} baris dengan patient_id kosong!"
    ov_tr_val = pids_by_split["train"] & pids_by_split["val"]
    ov_tr_te = pids_by_split["train"] & pids_by_split["test"]
    ov_val_te = pids_by_split["val"] & pids_by_split["test"]
    assert not ov_tr_val and not ov_tr_te and not ov_val_te, (
        f"ASSERT 3 GAGAL: Kebocoran patient_id lintas split! "
        f"train&val={len(ov_tr_val)}, train&test={len(ov_tr_te)}, val&test={len(ov_val_te)}"
    )

    # Assert 4: 0 exact SHA-256 duplicate lintas train / val / test
    sha_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    idx_to_split: dict[int, str] = {}
    for row in rows:
        r_idx = rel_to_idx[row["filepath"]]
        sha_by_split[row["split"]].add(results[r_idx].sha256)
        idx_to_split[r_idx] = row["split"]

    sha_tr_val = sha_by_split["train"] & sha_by_split["val"]
    sha_tr_te = sha_by_split["train"] & sha_by_split["test"]
    sha_val_te = sha_by_split["val"] & sha_by_split["test"]
    assert not sha_tr_val and not sha_tr_te and not sha_val_te, (
        f"ASSERT 4 GAGAL: Kebocoran SHA-256 lintas split! "
        f"train&val={len(sha_tr_val)}, train&test={len(sha_tr_te)}, val&test={len(sha_val_te)}"
    )

    # Cek tambahan: near-duplicate ketat lintas train / val / test
    cross_split_strict_near = 0
    for r_idx, sp_a in idx_to_split.items():
        for edge in strict_adj.get(r_idx, ()):
            other = edge.idx_b if edge.idx_a == r_idx else edge.idx_a
            sp_b = idx_to_split.get(other)
            if sp_b is not None and sp_a < sp_b:
                cross_split_strict_near += 1
    assert cross_split_strict_near == 0, (
        f"ASSERT 4B GAGAL: Ditemukan {cross_split_strict_near} pasangan strict near-duplicate lintas split!"
    )

    # Assert 5: class_idx dan srs_label 100% cocok dengan kontrak backend & db/init.sql
    backend_c2i, backend_smap, db_labels = _load_backend_and_db_contracts(workspace_root)
    assert backend_c2i == CANONICAL_CLASS_TO_IDX, (
        f"ASSERT 5 GAGAL: Kontrak DEFAULT_CLASS_TO_IDX backend berbeda: {backend_c2i}"
    )
    assert backend_smap == CANONICAL_SRS_LABEL_MAP, (
        f"ASSERT 5 GAGAL: Kontrak DEFAULT_SRS_LABEL_MAP backend berbeda: {backend_smap}"
    )
    assert set(CANONICAL_SRS_LABEL_MAP.values()) == db_labels, (
        f"ASSERT 5 GAGAL: Enum CHECK db/init.sql berbeda: {db_labels}"
    )

    contract_errors = 0
    non_odir_in_val_or_test = 0
    for row in rows:
        cname = row["class_name"]
        cidx = int(row["class_idx"])
        slabel = row["srs_label"]
        if (
            cname not in backend_c2i
            or backend_c2i[cname] != cidx
            or backend_smap[cname] != slabel
            or slabel not in db_labels
        ):
            contract_errors += 1
        if row["split"] in {"val", "test"} and row["source_dataset"] != "OIA-ODIR":
            non_odir_in_val_or_test += 1

    assert contract_errors == 0, (
        f"ASSERT 5 GAGAL: Ditemukan {contract_errors} baris melanggar kontrak class_idx/srs_label!"
    )
    assert non_odir_in_val_or_test == 0, (
        f"ASSERT 6 GAGAL: Split val/test tercemar dataset non-OIA-ODIR ({non_odir_in_val_or_test} baris)!"
    )

    return {
        "all_passed": True,
        "total_rows_verified": len(rows),
        "check_1_missing_or_non_posix_files": len(missing_files),
        "check_2_duplicate_filepaths": len(dup_fps),
        "check_3_patient_overlap_train_val": len(ov_tr_val),
        "check_3_patient_overlap_train_test": len(ov_tr_te),
        "check_3_patient_overlap_val_test": len(ov_val_te),
        "check_4_sha256_overlap_train_val": len(sha_tr_val),
        "check_4_sha256_overlap_train_test": len(sha_tr_te),
        "check_4_sha256_overlap_val_test": len(sha_val_te),
        "check_4b_strict_near_dup_cross_split": cross_split_strict_near,
        "check_5_backend_db_contract_mismatches": contract_errors,
        "check_6_val_test_external_contamination": non_odir_in_val_or_test,
    }


# =============================================================================
# FORMAT TABEL RINGKASAN TERMINAL & PENULISAN BERKAS OUTPUT
# =============================================================================
def build_distribution_summary(entries: list[ManifestEntry]) -> dict[str, Any]:
    """Menyusun tabel distribusi ``split x class_name``, imbalance ratio, dan asal data ``train``."""
    splits_order = ("train", "val", "test")
    dist_table: dict[str, dict[str, int]] = {
        sp: {c: 0 for c in SRS_CLASSES} for sp in splits_order
    }
    train_by_source: dict[str, dict[str, int]] = defaultdict(
        lambda: {c: 0 for c in SRS_CLASSES}
    )

    for e in entries:
        dist_table[e.split][e.class_name] += 1
        if e.split == "train":
            train_by_source[e.source_dataset][e.class_name] += 1

    imbalance_ratios: dict[str, float] = {}
    split_totals: dict[str, int] = {}
    for sp in splits_order:
        counts = [dist_table[sp][c] for c in SRS_CLASSES]
        split_totals[sp] = sum(counts)
        min_c = min(counts) if counts else 0
        max_c = max(counts) if counts else 0
        imbalance_ratios[sp] = round(max_c / float(min_c), 2) if min_c > 0 else 0.0

    overall_by_class = {
        c: sum(dist_table[sp][c] for sp in splits_order) for c in SRS_CLASSES
    }
    overall_min = min(overall_by_class.values())
    overall_max = max(overall_by_class.values())

    return {
        "split_x_class": dist_table,
        "split_totals": split_totals,
        "imbalance_ratio_by_split": imbalance_ratios,
        "overall_by_class": overall_by_class,
        "overall_total": len(entries),
        "overall_imbalance_ratio": round(overall_max / float(max(1, overall_min)), 2),
        "train_by_source_dataset": {
            src: {**cls_map, "total": sum(cls_map.values())}
            for src, cls_map in sorted(train_by_source.items())
        },
    }


def print_console_report(
    dist_summary: dict[str, Any],
    stats_and_weights: dict[str, Any],
    sanity_report: dict[str, Any],
    out_csv: Path,
    out_summary: Path,
    elapsed_sec: float,
) -> None:
    """Mencetak laporan ringkas hasil pembuatan manifest ke terminal."""
    print("\n" + "=" * 86)
    print("RINGKASAN MANIFEST DATASET BERSIH IRISVISION AI (4 KELAS KONTRAK SRS)")
    print("=" * 86)

    header = (
        f"{'Split':<10} | {'cataract (0)':>13} | {'diabetic_ret (1)':>16} | "
        f"{'glaucoma (2)':>13} | {'normal (3)':>11} | {'Total':>7} | {'IR':>7}"
    )
    print(header)
    print("-" * len(header))
    sxc = dist_summary["split_x_class"]
    for sp in ("train", "val", "test"):
        c_map = sxc[sp]
        tot = dist_summary["split_totals"][sp]
        ir = dist_summary["imbalance_ratio_by_split"][sp]
        print(
            f"{sp:<10} | {c_map['cataract']:>13,d} | {c_map['diabetic_retinopathy']:>16,d} | "
            f"{c_map['glaucoma']:>13,d} | {c_map['normal']:>11,d} | {tot:>7,d} | {ir:>6.2f}x"
        )
    print("-" * len(header))
    ov = dist_summary["overall_by_class"]
    print(
        f"{'TOTAL':<10} | {ov['cataract']:>13,d} | {ov['diabetic_retinopathy']:>16,d} | "
        f"{ov['glaucoma']:>13,d} | {ov['normal']:>11,d} | "
        f"{dist_summary['overall_total']:>7,d} | {dist_summary['overall_imbalance_ratio']:>6.2f}x"
    )

    print("\nKONTRIBUSI SUMBER DATASET PADA SPLIT TRAIN:")
    src_hdr = (
        f"{'Sumber Dataset':<26} | {'KATARAK':>8} | {'DR':>8} | "
        f"{'GLAUKOMA':>9} | {'NORMAL':>8} | {'Total':>7}"
    )
    print(src_hdr)
    print("-" * len(src_hdr))
    for src, cmap in dist_summary["train_by_source_dataset"].items():
        print(
            f"{src:<26} | {cmap['cataract']:>8,d} | {cmap['diabetic_retinopathy']:>8,d} | "
            f"{cmap['glaucoma']:>9,d} | {cmap['normal']:>8,d} | {cmap['total']:>7,d}"
        )

    print("\nREKOMENDASI PARAMETER TRAINING (SPLIT TRAIN):")
    print(
        f"  - Urutan Kelas (0..3)          : {stats_and_weights['class_weight_order']} "
        f"-> {stats_and_weights['srs_label_order']}"
    )
    print(
        f"  - CrossEntropy class_weight    : "
        f"{stats_and_weights['cross_entropy_balanced_weights']}"
    )
    print(
        f"  - Smoothed sqrt class_weight   : "
        f"{stats_and_weights['cross_entropy_sqrt_smoothed_weights']}"
    )
    rgb_all = stats_and_weights["train_rgb_overall"]
    print(f"  - Train RGB Mean (224x224)     : {rgb_all['mean']}")
    print(f"  - Train RGB Std  (224x224)     : {rgb_all['std']}")

    print("\nHASIL 6 VERIFIKASI OTOMATIS (SANITY ASSERTIONS):")
    print(
        f"  [PASS] 1. Eksistensi File & Path POSIX : "
        f"{sanity_report['check_1_missing_or_non_posix_files']} missing"
    )
    print(
        f"  [PASS] 2. Duplikat Filepath di CSV     : "
        f"{sanity_report['check_2_duplicate_filepaths']} duplikat"
    )
    print(
        f"  [PASS] 3. Patient-ID Overlap Lintas Split : "
        f"train&val={sanity_report['check_3_patient_overlap_train_val']}, "
        f"train&test={sanity_report['check_3_patient_overlap_train_test']}, "
        f"val&test={sanity_report['check_3_patient_overlap_val_test']}"
    )
    print(
        f"  [PASS] 4. Exact SHA-256 & Strict Near-Dup Lintas Split : "
        f"sha_tr_val={sanity_report['check_4_sha256_overlap_train_val']}, "
        f"sha_tr_te={sanity_report['check_4_sha256_overlap_train_test']}, "
        f"sha_val_te={sanity_report['check_4_sha256_overlap_val_test']}, "
        f"strict_near={sanity_report['check_4b_strict_near_dup_cross_split']}"
    )
    print(
        f"  [PASS] 5. Kontrak Backend & DB Schema  : "
        f"{sanity_report['check_5_backend_db_contract_mismatches']} mismatch"
    )
    print(
        f"  [PASS] 6. Sterilitas Val & Gold Test   : "
        f"{sanity_report['check_6_val_test_external_contamination']} kontaminasi non-OIA-ODIR"
    )
    print("=" * 86)
    print(f"Selesai dalam {elapsed_sec:.2f} detik.")
    print(f"  - CSV Manifest : {out_csv}")
    print(f"  - Summary JSON : {out_summary}")


# =============================================================================
# ENTRYPOINT CLI UTAMA
# =============================================================================
def parse_args() -> argparse.Namespace:
    """Mem-parsing argumen baris perintah (CLI) dengan nilai default lengkap."""
    parser = argparse.ArgumentParser(
        description=(
            "Bangun dataset_manifest.csv dan manifest_summary.json bersih "
            "untuk pelatihan MobileNetV2 vs ResNet-50 IrisVision AI."
        )
    )
    parser.add_argument(
        "--datasets-dir",
        type=Path,
        default=Path("datasets"),
        help="Direktori induk yang memuat 5 folder dataset (default: datasets).",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=Path("experiments/common/dataset_manifest.csv"),
        help="Path keluaran CSV manifest (default: experiments/common/dataset_manifest.csv).",
    )
    parser.add_argument(
        "--out-summary",
        type=Path,
        default=Path("experiments/common/manifest_summary.json"),
        help="Path keluaran ringkasan JSON (default: experiments/common/manifest_summary.json).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed acak deterministik untuk split pasien dan capped sampling (default: 42).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="Proporsi pasien OIA-ODIR Training Set untuk split val (default: 0.15).",
    )
    parser.add_argument(
        "--airogs-rg-cap",
        type=int,
        default=600,
        help="Batas maksimum sampel bersih EyePACS-AIROGS RG di split train (default: 600).",
    )
    parser.add_argument(
        "--fd3611-normal-cap",
        type=int,
        default=400,
        help="Batas maksimum sampel bersih FD3611 Normal di split train (default: 400).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, max(1, os.cpu_count() or 4)),
        help="Jumlah proses worker paralel untuk pemindaian gambar (default: otomatis <= 8).",
    )
    return parser.parse_args()


def main() -> None:
    """Mengorkestrasi penemuan data, kurasi 5 dataset, verifikasi, dan ekspor manifest."""
    t0 = time.perf_counter()
    args = parse_args()

    datasets_dir = (
        args.datasets_dir.resolve()
        if args.datasets_dir.is_absolute()
        else (WORKSPACE_ROOT / args.datasets_dir).resolve()
    )
    out_csv = (
        args.out_csv.resolve()
        if args.out_csv.is_absolute()
        else (WORKSPACE_ROOT / args.out_csv).resolve()
    )
    out_summary = (
        args.out_summary.resolve()
        if args.out_summary.is_absolute()
        else (WORKSPACE_ROOT / args.out_summary).resolve()
    )

    if not datasets_dir.is_dir():
        raise FileNotFoundError(f"Direktori datasets tidak ditemukan: {datasets_dir}")

    print(f"[1/5] Memindai metadata & struktur dataset di: {datasets_dir} (READ-ONLY)")
    discovered, infos = discover_target_datasets(datasets_dir, WORKSPACE_ROOT)
    info_by_type: dict[str, DatasetDiscoveryInfo] = {
        inf.dataset_type: inf for inf in infos
    }
    required_types = {"oia_odir", "csdi", "gunavenkatdoddi", "fd3611", "eyepacs_airogs"}
    missing_types = sorted(required_types - set(info_by_type.keys()))
    if missing_types:
        raise RuntimeError(
            f"Dataset wajib belum lengkap di {datasets_dir}. Tipe hilang: {missing_types}"
        )
    print(
        f"      Terdeteksi {len(infos)} dataset dengan total {len(discovered):,d} berkas citra."
    )

    print(
        f"[2/5] Memverifikasi integritas piksel, SHA-256, & Inscribed-FOV dHash "
        f"({args.workers} workers)..."
    )
    results = run_parallel_image_audit(discovered, workers=args.workers)
    corrupt_files = [r.meta.rel_path for r in results if r.is_corrupt]
    if corrupt_files:
        print(f"      PERINGATAN: {len(corrupt_files)} berkas korup dilewati: {corrupt_files[:5]}")

    print("[3/5] Membangun graf deduplikasi 2-tahap lintas 5 dataset...")
    all_edges, strict_adj, conservative_adj = build_global_duplicate_graph(
        results, max_hamming=4
    )
    edge_counts = Counter(e.match_kind for e in all_edges)
    print(
        f"      Graf duplikat siap: sha256={edge_counts['sha256']}, "
        f"strict_near_dup={edge_counts['strict_near_dup']}, "
        f"conservative_near_dup={edge_counts['conservative_near_dup']}"
    )

    # Kelompokkan indeks hasil audit berdasarkan dataset_type agar tahan perubahan nama folder
    ds_name_to_type = {inf.dataset_name: inf.dataset_type for inf in infos}
    indices_by_type: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(results):
        indices_by_type[ds_name_to_type[r.meta.dataset_name]].append(idx)

    odir_indices = indices_by_type["oia_odir"]
    csdi_indices = indices_by_type["csdi"]
    kaggle_indices = indices_by_type["gunavenkatdoddi"]
    fd_indices = indices_by_type["fd3611"]
    airogs_indices = indices_by_type["eyepacs_airogs"]

    print("[4/5] Menjalankan aturan kurasi 5 dataset & anti-leakage...")
    # 1) Tulang punggung OIA-ODIR
    odir_entries, odir_log = curate_oia_odir(
        odir_indices=odir_indices,
        results=results,
        strict_adj=strict_adj,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    # 2) Suplemen train CSDI-main
    csdi_entries, csdi_log = curate_csdi(
        csdi_indices=csdi_indices,
        odir_all_set=set(odir_indices),
        results=results,
        strict_adj=strict_adj,
    )

    # 3) Suplemen train gunavenkatdoddi-kaggle (HANYA HD PNG unik di luar CSDI, ODIR, FD3611)
    kaggle_block_ref = set(csdi_indices) | set(odir_indices) | set(fd_indices)
    kaggle_entries, kaggle_log = curate_kaggle_hd_png(
        kaggle_indices=kaggle_indices,
        reference_block_set=kaggle_block_ref,
        results=results,
        strict_adj=strict_adj,
    )

    # 4) Suplemen train FD3611 (DR penuh + Normal capped by PatientID)
    fd_external_block = (
        set(odir_indices)
        | set(csdi_indices)
        | {e.result_idx for e in kaggle_entries}
    )
    fd_entries, fd_log = curate_fd3611(
        fd_indices=fd_indices,
        external_block_set=fd_external_block,
        results=results,
        strict_adj=strict_adj,
        normal_cap=args.fd3611_normal_cap,
        seed=args.seed,
    )

    # 5) Suplemen train EyePACS-AIROGS-light-V2 (RG capped, 0% NRG)
    airogs_external_all = (
        set(odir_indices)
        | set(csdi_indices)
        | set(kaggle_indices)
        | set(fd_indices)
    )
    airogs_entries, airogs_log = curate_airogs_rg(
        airogs_indices=airogs_indices,
        external_all_set=airogs_external_all,
        results=results,
        strict_adj=strict_adj,
        conservative_adj=conservative_adj,
        rg_cap=args.airogs_rg_cap,
        seed=args.seed,
    )

    # Gabungkan seluruh entri dan urutkan secara deterministik (train -> val -> test, class_idx, filepath)
    split_order = {"train": 0, "val": 1, "test": 2}
    all_entries = (
        odir_entries + csdi_entries + kaggle_entries + fd_entries + airogs_entries
    )
    all_entries.sort(
        key=lambda e: (split_order[e.split], e.class_idx, e.source_dataset, e.filepath)
    )

    print(f"[5/5] Menulis manifest CSV, menghitung RGB train pasca-crop, & 6 sanity checks...")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for entry in all_entries:
            writer.writerow(entry.to_csv_dict())

    dist_summary = build_distribution_summary(all_entries)
    stats_and_weights = compute_train_rgb_and_class_weights(
        all_entries, results, WORKSPACE_ROOT
    )
    sanity_report = run_manifest_sanity_checks(
        out_csv, results, strict_adj, WORKSPACE_ROOT
    )

    elapsed = time.perf_counter() - t0
    summary_payload: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "elapsed_seconds": round(elapsed, 2),
        "parameters": {
            "datasets_dir": args.datasets_dir.as_posix(),
            "out_csv": args.out_csv.as_posix(),
            "out_summary": args.out_summary.as_posix(),
            "seed": args.seed,
            "val_ratio": args.val_ratio,
            "airogs_rg_cap": args.airogs_rg_cap,
            "fd3611_normal_cap": args.fd3611_normal_cap,
            "workers": args.workers,
        },
        "canonical_contract": {
            "class_to_idx": CANONICAL_CLASS_TO_IDX,
            "srs_label_map": CANONICAL_SRS_LABEL_MAP,
            "manifest_columns": list(MANIFEST_COLUMNS),
        },
        "global_scan_overview": {
            "total_images_scanned": len(results),
            "corrupt_images_count": len(corrupt_files),
            "corrupt_images": corrupt_files,
            "duplicate_graph_edges": dict(edge_counts),
        },
        "distribution": dist_summary,
        "training_recommendations": stats_and_weights,
        "sanity_checks": sanity_report,
        "curation_details": {
            "oia_odir": odir_log,
            "csdi_main": csdi_log,
            "gunavenkatdoddi_kaggle": kaggle_log,
            "fd3611": fd_log,
            "eyepacs_airogs_light_v2": airogs_log,
        },
    }

    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print_console_report(
        dist_summary=dist_summary,
        stats_and_weights=stats_and_weights,
        sanity_report=sanity_report,
        out_csv=out_csv,
        out_summary=out_summary,
        elapsed_sec=elapsed,
    )


if __name__ == "__main__":
    main()
