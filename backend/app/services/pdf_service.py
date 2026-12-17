"""A4 PDF Referral & Screening Summary Generator (R-01, FR-REV-08, FR-REV-09)."""

from __future__ import annotations

import io
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

TZ_LABELS = {
    "Asia/Jakarta": "WIB",
    "Asia/Makassar": "WITA",
    "Asia/Jayapura": "WIT",
}

CLASS_LABELS = {
    "NORMAL": "Normal",
    "KATARAK": "Katarak",
    "DR": "Diabetic Retinopathy",
    "GLAUKOMA": "Glaukoma",
}

REKOMENDASI_LABELS = {
    "pantau_rutin": "Pantau Rutin di Faskes",
    "rujuk_terjadwal": "Rujuk Terjadwal ke Dokter Mata",
    "rujuk_segera": "Rujuk Segera / CITO",
}

KELUHAN_LABELS = {
    "kabur_bertahap": "Pandangan kabur bertahap",
    "turun_mendadak": "Penurunan penglihatan mendadak",
    "nyeri_mata": "Nyeri pada bola mata",
    "mata_merah": "Mata merah berulang",
    "kilatan_tirai": "Kilatan cahaya / bayangan seperti tirai",
    "floaters": "Bintik melayang (floaters)",
    "tidak_ada": "Tidak ada keluhan mata",
}


def format_dt_local(dt: datetime | None, zona_waktu: str) -> str:
    if dt is None:
        return "-"
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    local_dt = dt.astimezone(ZoneInfo(zona_waktu))
    label = TZ_LABELS.get(zona_waktu, "WIB")
    return f"{local_dt.strftime('%d-%m-%Y %H:%M')} {label}"


def generate_referral_pdf(
    *,
    faskes_nama: str,
    faskes_jenis: str,
    faskes_alamat: str | None,
    zona_waktu: str,
    nama_pasien: str,
    no_rm: str | None,
    usia: int,
    jenis_kelamin: str,
    screening_date: datetime,
    status_dm: str,
    lama_dm_tahun: int | None,
    gula_darah_mgdl: int | None,
    jenis_gula_darah: str | None,
    keluhan: list[str],
    ai_eyes: list[dict],
    triase_final: str,
    rekomendasi: str,
    rs_tujuan: str | None,
    catatan_dokter: str | None,
    dokter_nama: str,
    dokter_no_str: str | None,
) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocTitle", parent=styles["Heading1"], fontSize=14, alignment=1, spaceAfter=4
    )
    sub_style = ParagraphStyle(
        "DocSub", parent=styles["Normal"], fontSize=9.5, alignment=1, textColor=colors.HexColor("#475569")
    )
    sec_style = ParagraphStyle(
        "SecHeader", parent=styles["Heading2"], fontSize=10.5, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#0f766e")
    )
    normal_style = ParagraphStyle("Body", parent=styles["Normal"], fontSize=9.5, leading=13)
    disclaimer_style = ParagraphStyle(
        "Disclaimer",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#78350f"),
        backColor=colors.HexColor("#fef3c7"),
        borderPadding=6,
    )

    elements = []

    # Kop Faskes
    elements.append(Paragraph(faskes_jenis.replace("_", " ").upper(), sub_style))
    elements.append(Paragraph(faskes_nama, title_style))
    if faskes_alamat:
        elements.append(Paragraph(faskes_alamat, sub_style))
    elements.append(Spacer(1, 6))
    elements.append(Paragraph("SURAT RUJUKAN & RINGKASAN SCREENING RETINA", title_style))
    elements.append(Paragraph(f"Tanggal Pemeriksaan: {format_dt_local(screening_date, zona_waktu)}", sub_style))
    elements.append(Spacer(1, 8))

    # Identitas Pasien
    elements.append(Paragraph("Identitas Pasien & Anamnesis", sec_style))
    jk_text = "Laki-laki" if jenis_kelamin == "L" else "Perempuan"
    dm_text = f"Ya ({lama_dm_tahun} tahun)" if status_dm == "ya" and lama_dm_tahun is not None else status_dm.replace("_", " ").title()
    gd_text = f"{gula_darah_mgdl} mg/dL ({jenis_gula_darah or '-'})" if gula_darah_mgdl else "-"
    keluhan_text = ", ".join(KELUHAN_LABELS.get(k, k) for k in (keluhan or [])) or "-"

    patient_rows = [
        ["Nama Pasien", nama_pasien, "No. Rekam Medis", no_rm or "-"],
        ["Usia / Jenis Kelamin", f"{usia} tahun / {jk_text}", "Riwayat Diabetes", dm_text],
        ["Gula Darah Terakhir", gd_text, "Keluhan Mata", keluhan_text],
    ]
    t_patient = Table(patient_rows, colWidths=[38 * mm, 52 * mm, 36 * mm, 48 * mm])
    t_patient.setStyle(
        TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f8fafc")),
            ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#f8fafc")),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("PADDING", (0, 0), (-1, -1), 5),
        ])
    )
    elements.append(t_patient)

    # Hasil AI per mata
    elements.append(Paragraph("Hasil Analisis Citra Fundus (AI Decision Support)", sec_style))
    ai_rows = [["Sisi Mata", "Prediksi AI", "Confidence", "Versi Model"]]
    for eye in ai_eyes:
        eye_name = "Oculus Dexter (OD / Kanan)" if eye["sisi_mata"] == "OD" else "Oculus Sinister (OS / Kiri)"
        ai_rows.append([
            eye_name,
            CLASS_LABELS.get(eye["kelas_prediksi"], eye["kelas_prediksi"]),
            f"{eye['confidence'] * 100:.1f}%",
            eye["model_version"],
        ])
    t_ai = Table(ai_rows, colWidths=[52 * mm, 46 * mm, 28 * mm, 48 * mm])
    t_ai.setStyle(
        TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("PADDING", (0, 0), (-1, -1), 5),
        ])
    )
    elements.append(t_ai)

    # Keputusan & Rekomendasi Dokter
    elements.append(Paragraph("Verifikasi & Rekomendasi Dokter", sec_style))
    rev_rows = [
        ["Level Risiko Final", triase_final.upper()],
        ["Rekomendasi Tindak Lanjut", REKOMENDASI_LABELS.get(rekomendasi, rekomendasi)],
        ["Fasilitas Rujukan Tujuan", rs_tujuan or "-"],
        ["Catatan Dokter", catatan_dokter or "-"],
    ]
    t_rev = Table(rev_rows, colWidths=[48 * mm, 126 * mm])
    t_rev.setStyle(
        TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f8fafc")),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("PADDING", (0, 0), (-1, -1), 5),
        ])
    )
    elements.append(t_rev)
    elements.append(Spacer(1, 14))

    # Tanda tangan dokter
    sig_text = f"Dokter Penanggung Jawab,<br/><br/><br/><b>{dokter_nama}</b>"
    if dokter_no_str:
        sig_text += f"<br/>No. STR: {dokter_no_str}"
    elements.append(Paragraph(sig_text, ParagraphStyle("Sig", parent=normal_style, alignment=2)))
    elements.append(Spacer(1, 14))

    # Mandatory Disclaimer (FR-REV-09)
    elements.append(
        Paragraph(
            "<b>Pemberitahuan Penting:</b> Alat ini memberikan bantuan inferensi ML, bukan diagnosis medis final. "
            "Dokumen ini bersifat rahasia dan hanya digunakan untuk keperluan rujukan serta tindak lanjut klinis.",
            disclaimer_style,
        )
    )

    doc.build(elements)
    return buf.getvalue()
