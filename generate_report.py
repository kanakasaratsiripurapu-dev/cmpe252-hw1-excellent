# generate_report.py
# run this after the notebook generates the plots + csvs
# pip install reportlab

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
import os

def make_report():
    doc = SimpleDocTemplate("019132776.pdf", pagesize=letter,
                            topMargin=0.75*inch, bottomMargin=0.75*inch)
    styles = getSampleStyleSheet()

    title_s = ParagraphStyle("MyTitle", parent=styles["Title"], fontSize=18, spaceAfter=6)
    sub_s = ParagraphStyle("MySub", parent=styles["Normal"], fontSize=11,
                            alignment=TA_CENTER, spaceAfter=12, textColor=colors.grey)
    h2 = styles["Heading2"]
    body = styles["Normal"]
    body.spaceAfter = 6
    cap_s = ParagraphStyle("Caption", parent=body, alignment=TA_CENTER, fontSize=9)

    content = []

    # title
    content.append(Paragraph("CUDA Core vs Tensor Core GEMM Benchmark", title_s))
    content.append(Paragraph("Homework 1 — Excellent Option", sub_s))
    content.append(Spacer(1, 6))

    info_table = Table([
        ["Author:", "KANAKA SARAT SIRIPURAPU"],
        ["ID:", "019132776"],
        ["Course:", "CMPE 252 — AI and Data Engineering"],
    ], colWidths=[1.2*inch, 4*inch])
    info_table.setStyle(TableStyle([
        ("FONTNAME", (0,0), (0,-1), "Helvetica-Bold"),
        ("ALIGN", (0,0), (-1,-1), "LEFT"),
        ("BOTTOMPADDING", (0,0), (-1,-1), 2),
    ]))
    content.append(info_table)
    content.append(Spacer(1, 18))

    # intro
    content.append(Paragraph("1. Introduction", h2))
    content.append(Paragraph(
        "This report compares the performance of traditional CUDA core FP32 matrix multiplication "
        "against Tensor Core accelerated TF32 GEMM. The comparison is done using both a PyTorch "
        "fully connected layer and raw cuBLAS calls in CUDA C++. I swept across multiple matrix "
        "sizes with proper warm-up and GPU event timing to get accurate measurements.", body))
    content.append(Spacer(1, 6))

    # implementation
    content.append(Paragraph("2. Implementation", h2))
    content.append(Paragraph(
        "<b>PyTorch:</b> I built a 3-layer FC model (Linear-ReLU-Linear-ReLU-Linear) and "
        "benchmarked it with TF32 toggled on and off using torch.backends.cuda.matmul.allow_tf32. "
        "The timing uses torch.cuda.Event for accurate GPU-side measurement.", body))
    content.append(Spacer(1, 4))
    content.append(Paragraph(
        "<b>cuBLAS:</b> For the C++ version, I used cublasSgemm for the FP32 baseline with "
        "CUBLAS_DEFAULT_MATH mode, and cublasGemmEx with CUBLAS_COMPUTE_32F_FAST_TF32 for the "
        "tensor core path. Both use float inputs and outputs, only the internal compute differs.", body))
    content.append(Spacer(1, 4))
    content.append(Paragraph(
        "<b>Methodology:</b> 50 warm-up iterations, then 200 timed iterations with CUDA events. "
        "I made sure to call cudaDeviceSynchronize before starting the timer. Throughput is "
        "calculated as 2*M*N*K / time.", body))
    content.append(Spacer(1, 12))

    # results
    content.append(Paragraph("3. Results", h2))
    content.append(Paragraph(
        "Below are the latency, throughput, and speedup plots from both benchmarks.", body))

    plots = [
        ("pytorch_latency.png", "Fig 1: PyTorch FC Latency"),
        ("pytorch_throughput.png", "Fig 2: PyTorch FC Throughput"),
        ("pytorch_speedup.png", "Fig 3: PyTorch TF32 Speedup"),
        ("cublas_latency.png", "Fig 4: cuBLAS GEMM Latency"),
        ("cublas_throughput.png", "Fig 5: cuBLAS GEMM Throughput"),
        ("cublas_speedup.png", "Fig 6: cuBLAS TF32 Speedup"),
        ("combined_speedup.png", "Fig 7: PyTorch vs cuBLAS Speedup Comparison"),
    ]
    for fname, caption in plots:
        if os.path.exists(fname):
            content.append(Image(fname, width=6*inch, height=2.5*inch))
            content.append(Paragraph(f"<i>{caption}</i>", cap_s))
            content.append(Spacer(1, 10))
        else:
            content.append(Paragraph(f"[{caption} - plot not found, run notebook first]", body))
            content.append(Spacer(1, 6))

    # analysis
    content.append(PageBreak())
    content.append(Paragraph("4. Analysis", h2))
    content.append(Paragraph(
        "The results show that tensor cores give a clear speedup for large matrices "
        "(roughly 1024 and above). For small sizes like 256x256 there's basically no difference "
        "because the overhead of launching the kernel dominates the actual compute time.", body))
    content.append(Spacer(1, 4))
    content.append(Paragraph(
        "The cuBLAS benchmark shows bigger speedups than PyTorch because it's measuring pure GEMM "
        "without the extra overhead from Python, ReLU, and memory management that PyTorch adds.", body))
    content.append(Spacer(1, 4))
    content.append(Paragraph(
        "TF32 works by truncating the FP32 mantissa from 23 bits to 10 bits before feeding it "
        "to the tensor core. The accumulation is still done in FP32. This gives you the speed of "
        "tensor cores with accuracy that's good enough for deep learning workloads. NVIDIA has "
        "shown that training convergence and model accuracy are essentially the same with TF32.", body))
    content.append(Spacer(1, 4))
    content.append(Paragraph(
        "The key hardware difference: CUDA cores do one FMA per clock per core, while tensor cores "
        "do a 4x4x4 matrix multiply-accumulate per clock, which is 64 FMAs at once.", body))
    content.append(Spacer(1, 12))

    # how to run
    content.append(Paragraph("5. How to Run", h2))
    content.append(Paragraph(
        "1. Open hw1_excellent.ipynb in Google Colab with GPU runtime<br/>"
        "2. Run all cells - it does both PyTorch and cuBLAS benchmarks<br/>"
        "3. For standalone cuBLAS: nvcc -O3 -lcublas benchmark_cublas.cu -o benchmark_cublas<br/>"
        "4. For the PDF report: pip install reportlab &amp;&amp; python generate_report.py", body))
    content.append(Spacer(1, 12))

    # refs
    content.append(Paragraph("6. References", h2))
    content.append(Paragraph(
        "- NVIDIA TF32 documentation<br/>"
        "- cuBLAS library documentation<br/>"
        "- PyTorch docs on TF32 matmul settings<br/>"
        "- Course assignment specification", body))

    doc.build(content)
    print("Report saved to 019132776.pdf")

if __name__ == "__main__":
    make_report()
