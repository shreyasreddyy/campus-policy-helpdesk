"""Generate fictional demonstration college policy PDFs for Campus Policy Helpdesk.

All documents are explicitly labeled as fictional demonstration data and include
page numbers, realistic academic sections, and two deliberately conflicting
attendance circulars to verify conflict detection.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

SAMPLE_DIR = Path(__file__).resolve().parent


def _draw_header_footer(canvas, doc, doc_title: str) -> None:
    """Render banner warning and page numbers on every PDF page."""
    canvas.saveState()
    width, height = LETTER

    # Top fictional disclaimer banner
    canvas.setFillColor(colors.HexColor("#1E3A8A"))
    canvas.rect(0.6 * inch, height - 0.55 * inch, width - 1.2 * inch, 0.28 * inch, fill=1, stroke=0)
    canvas.setFillColor(colors.white)
    canvas.setFont("Helvetica-Bold", 8)
    canvas.drawCentredString(
        width / 2,
        height - 0.45 * inch,
        "FICTIONAL DEMONSTRATION POLICY — NOT REAL COLLEGE REGULATIONS | WESTBRIDGE INSTITUTE OF TECHNOLOGY",
    )

    # Footer with document title & page number
    canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
    canvas.line(0.6 * inch, 0.55 * inch, width - 0.6 * inch, 0.55 * inch)
    canvas.setFillColor(colors.HexColor("#475569"))
    canvas.setFont("Helvetica", 8.5)
    canvas.drawString(0.6 * inch, 0.36 * inch, doc_title)
    canvas.drawRightString(width - 0.6 * inch, 0.36 * inch, f"Page {doc.page}")
    canvas.restoreState()


def _build_pdf(
    filename: str,
    title: str,
    subtitle: str,
    pages_sections: Sequence[Sequence[tuple[str, str]]],
) -> Path:
    """Build a multi-page formatted PDF with ReportLab."""
    output_path = SAMPLE_DIR / filename
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=LETTER,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.85 * inch,
        bottomMargin=0.8 * inch,
        title=title,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "PolicyTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=16,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "PolicySubtitle",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=10,
        textColor=colors.HexColor("#475569"),
        spaceAfter=14,
    )
    heading_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        textColor=colors.HexColor("#1E3A8A"),
        spaceBefore=10,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "PolicyBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10.5,
        leading=15,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=8,
    )

    story = [
        Paragraph(title, title_style),
        Paragraph(subtitle, subtitle_style),
        Table(
            [["Document Status: Fictional Sample Data for Academic RAG Testing"]],
            colWidths=[6.9 * inch],
            style=TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EFF6FF")),
                    ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#1E3A8A")),
                    ("FONTNAME", (0, 0), (-1, -1), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                    ("PADDING", (0, 0), (-1, -1), 6),
                    ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#BFDBFE")),
                ]
            ),
        ),
        Spacer(1, 12),
    ]

    for page_idx, sections in enumerate(pages_sections):
        if page_idx > 0:
            story.append(PageBreak())
        for heading, body in sections:
            story.append(Paragraph(heading, heading_style))
            for para in body.strip().split("\n\n"):
                story.append(Paragraph(para.strip().replace("\n", "<br/>"), body_style))

    def on_page(canvas, document):
        _draw_header_footer(canvas, document, filename)

    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    return output_path


def generate_all_sample_pdfs() -> list[Path]:
    """Generate all 6 fictional demonstration college policy PDFs."""
    created: list[Path] = []

    # 1. attendance_policy.pdf
    created.append(
        _build_pdf(
            filename="attendance_policy.pdf",
            title="Student Attendance Policy Handbook",
            subtitle="Westbridge Institute of Technology — Office of Academic Affairs (Fictional Demo)",
            pages_sections=[
                [
                    (
                        "1. Minimum Attendance Requirement",
                        "All full-time undergraduate and postgraduate students are required to maintain a "
                        "minimum attendance of 75% in aggregate across lectures, tutorials, and laboratory "
                        "sessions for each enrolled course in a semester.\n\n"
                        "Attendance is recorded digitally during every scheduled class hour and published "
                        "weekly on the Student Academic Portal. Students falling below 75% at mid-semester "
                        "receive an automated Academic Advisory Notice.",
                    ),
                    (
                        "2. Calculation of Attendance Percentage",
                        "Attendance percentage is calculated as (Classes Attended / Total Classes Conducted) "
                        "multiplied by 100. Official college-sponsored technical competitions, NSS camps, "
                        "and university sports representation approved in advance by the Dean of Student "
                        "Affairs are marked as On-Duty (OD) and counted as attended sessions.",
                    ),
                ],
                [
                    (
                        "3. Medical Condonation and Shortfall Relaxation",
                        "Students whose attendance falls between 65% and 74.9% solely due to documented "
                        "medical emergencies or hospitalization may apply for condonation up to 10%. "
                        "Applications must be submitted within 5 working days of resuming classes, "
                        "accompanied by a certified medical report countersigned by the Campus Medical Officer.\n\n"
                        "A student may avail medical condonation at most twice during an entire degree program.",
                    ),
                    (
                        "4. Detention and Debarment Rules",
                        "Students with less than 65% attendance in any course—even after considering "
                        "approved On-Duty leave—are detained from appearing in the End-Semester Examination "
                        "for that course and must re-register when the course is offered next.",
                    ),
                ],
            ],
        )
    )

    # 2. examination_rules.pdf
    created.append(
        _build_pdf(
            filename="examination_rules.pdf",
            title="Examination & Assessment Regulations",
            subtitle="Westbridge Institute of Technology — Controller of Examinations (Fictional Demo)",
            pages_sections=[
                [
                    (
                        "1. Assessment Structure and Passing Standards",
                        "Each credit course is evaluated through Continuous Internal Assessment (40% weightage) "
                        "and an End-Semester Examination (60% weightage). To pass a course, a student must "
                        "secure at least 40% in the End-Semester Examination and 45% overall combined score.",
                    ),
                    (
                        "2. Missed Internal Assessment Policy",
                        "If a student misses a scheduled Internal Assessment (quiz, mid-term test, or lab "
                        "evaluation) due to a verifiable medical emergency, bereavement in the immediate family, "
                        "or approved On-Duty university representation, the student must submit a written "
                        "Re-Test Request with supporting documentation to the Head of Department within 48 hours "
                        "of the missed assessment.\n\n"
                        "Upon approval by the Department Assessment Committee, one Make-Up Internal Assessment "
                        "is conducted within 10 working days of the original test date. Unexcused absence from "
                        "an internal assessment results in zero marks for that assessment component, with no "
                        "automatic second attempt.",
                    ),
                ],
                [
                    (
                        "3. Hall Ticket and Examination Conduct",
                        "Students must carry a valid Student ID card and downloaded Hall Ticket to enter the "
                        "examination hall. Electronic communication devices, smartwatches, and unauthorized "
                        "notes are strictly prohibited. Any form of academic malpractice results in immediate "
                        "cancellation of the examination and referral to the Examination Disciplinary Committee.",
                    ),
                    (
                        "4. Answer Script Viewing and Revaluation",
                        "Students may apply for photocopy inspection and revaluation of End-Semester "
                        "Examination answer scripts through the Examination Portal within 7 calendar days "
                        "of official result publication by paying the prescribed verification fee of Rs. 500 per course.",
                    ),
                ],
            ],
        )
    )

    # 3. library_policy.pdf
    created.append(
        _build_pdf(
            filename="library_policy.pdf",
            title="Central Library Rules & Borrowing Policy",
            subtitle="Westbridge Institute of Technology — Central Knowledge Resource Center (Fictional Demo)",
            pages_sections=[
                [
                    (
                        "1. Library Membership and Borrowing Privileges",
                        "All enrolled students and active faculty members receive library borrowing privileges "
                        "linked to their Campus Smart ID Card.\n\n"
                        "Borrowing limits and loan durations are as follows:\n"
                        "- Undergraduate Students: Maximum 4 books for a loan period of 14 days.\n"
                        "- Postgraduate Students: Maximum 6 books for a loan period of 21 days.\n"
                        "- Doctoral Scholars & Faculty: Maximum 10 books for a loan period of 30 days.",
                    ),
                    (
                        "2. Renewals and Reference Materials",
                        "Borrowed books may be renewed online up to 2 consecutive times provided no other "
                        "patron has placed a reservation hold on the title. Reference books, rare collections, "
                        "bound thesis volumes, and current periodicals are strictly for in-library reading "
                        "and cannot be checked out.",
                    ),
                ],
                [
                    (
                        "3. Overdue Fines and Lost Books",
                        "Late return of borrowed books attracts an overdue fine of Rs. 5 per day per book for "
                        "the first 14 overdue days, and Rs. 10 per day thereafter. Borrowing privileges are "
                        "temporarily suspended if unpaid fines exceed Rs. 200.\n\n"
                        "If a borrowed book is lost or damaged beyond repair, the borrower must replace it "
                        "with an identical new edition or pay 1.5 times the current catalog price plus a "
                        "Rs. 100 cataloging and processing fee.",
                    ),
                    (
                        "4. Reading Hall Conduct",
                        "Strict silence must be maintained inside the main reading hall. Food and beverages "
                        "(except sealed water bottles) are prohibited inside library stack areas.",
                    ),
                ],
            ],
        )
    )

    # 4. scholarship_guidelines.pdf
    created.append(
        _build_pdf(
            filename="scholarship_guidelines.pdf",
            title="Student Scholarship & Financial Aid Guidelines",
            subtitle="Westbridge Institute of Technology — Office of Student Financial Aid (Fictional Demo)",
            pages_sections=[
                [
                    (
                        "1. Available Scholarship Categories",
                        "Westbridge Institute offers three institutional scholarship programs:\n"
                        "a) Academic Merit Scholarship: Awards a 50% tuition waiver to students ranking in the "
                        "top 5% of their department with a minimum CGPA of 8.50 and no backlog courses.\n"
                        "b) Merit-cum-Means Financial Assistance: Awards 25% to 75% tuition support to students "
                        "with a minimum CGPA of 7.50 whose annual gross family income is below Rs. 6,00,000.\n"
                        "c) Sports & Cultural Excellence Grant: Provides a Rs. 25,000 annual stipend to "
                        "state or national medalists representing the institute.",
                    ),
                    (
                        "2. How to Apply for a Scholarship",
                        "Students must submit applications online through the Student Financial Aid Portal "
                        "(Portal -> Financial Aid -> Annual Scholarship Application) before October 15 each "
                        "academic year. Late or incomplete applications are not accepted.",
                    ),
                ],
                [
                    (
                        "3. Required Supporting Documents",
                        "Applicants must upload PDF copies of: (1) Official previous semester grade transcripts, "
                        "(2) Valid family income certificate issued by a competent revenue authority (for "
                        "Merit-cum-Means applicants), (3) Student bank passbook front page for direct benefit "
                        "transfer, and (4) Achievement certificates (for Sports/Cultural grants).",
                    ),
                    (
                        "4. Selection, Disbursement, and Renewal",
                        "The Scholarship Review Committee verifies applications within 30 working days of the "
                        "deadline. Approved awards are credited directly to tuition accounts or linked student "
                        "bank accounts by December 10. Scholarships are renewed annually only if the recipient "
                        "maintains the required CGPA and has zero disciplinary violations.",
                    ),
                ],
            ],
        )
    )

    # 5. circular_attendance_update_a.pdf (Conflicting Circular A: 75%)
    created.append(
        _build_pdf(
            filename="circular_attendance_update_a.pdf",
            title="Academic Circular AC/2026/104: Attendance Requirement (Notice A)",
            subtitle="Office of the Academic Registrar — Fictional Conflicting Policy Circular A",
            pages_sections=[
                [
                    (
                        "Attendance Requirement Directive (Circular A)",
                        "Circular Reference: AC/2026/104 (Issued for Undergraduate & Postgraduate Programs)\n\n"
                        "In accordance with the Academic Senate baseline policy, the minimum attendance "
                        "requirement to be eligible for End-Semester Examinations across all degree programs "
                        "is 75% in lectures and laboratory classes combined.\n\n"
                        "Course coordinators must notify students whose attendance falls below 75% at the "
                        "end of Week 8.",
                    ),
                ],
            ],
        )
    )

    # 6. circular_attendance_update_b.pdf (Conflicting Circular B: 85%)
    created.append(
        _build_pdf(
            filename="circular_attendance_update_b.pdf",
            title="Academic Circular AC/2026/109: Attendance Requirement (Notice B)",
            subtitle="Dean of Engineering & Professional Studies — Fictional Conflicting Policy Circular B",
            pages_sections=[
                [
                    (
                        "Revised Attendance Requirement Directive (Circular B)",
                        "Circular Reference: AC/2026/109 (Issued for Degree Programs)\n\n"
                        "Under the revised quality assurance benchmark, the minimum attendance requirement "
                        "to be eligible for End-Semester Examinations across all degree programs is 85% "
                        "in lectures and laboratory classes combined.\n\n"
                        "Students scoring below 85% attendance shall not receive automated hall ticket "
                        "clearance without review by the Academic Appeals Committee.",
                    ),
                ],
            ],
        )
    )

    return created


if __name__ == "__main__":
    paths = generate_all_sample_pdfs()
    for p in paths:
        print(f"Generated: {p.name}")
