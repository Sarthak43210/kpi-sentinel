import { useState } from "react";
import { ChevronDown } from "lucide-react";

export function AboutSection() {
  const [open, setOpen] = useState(false);

  return (
    <section
      aria-labelledby="about-heading"
      className="rounded-xl border border-[#E2E8F0] bg-white"
    >
      <button
        id="about-heading"
        type="button"
        aria-expanded={open}
        aria-controls="about-content"
        onClick={() => setOpen((prev) => !prev)}
        className="flex w-full items-center justify-between px-6 py-4 text-left transition-colors hover:bg-[#F8FAFC] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-[#2563EB] rounded-xl"
      >
        <span className="text-[15px] font-semibold text-[#0F172A]">
          About this project
        </span>
        <ChevronDown
          className={`h-4 w-4 text-[#64748B] transition-transform duration-200 ${
            open ? "rotate-180" : ""
          }`}
          aria-hidden="true"
        />
      </button>

      {open && (
        <div
          id="about-content"
          className="border-t border-[#E2E8F0] px-6 py-5 space-y-4 text-[14.5px] leading-relaxed text-[#475569]"
        >
          <p>
            A foundation model is a large neural network first trained using self-supervised
            learning on huge collections of unlabelled data so it discovers rich, general visual
            patterns on its own. Inspired by{" "}
            <em className="text-[#0F172A] not-italic font-medium">
              RETFound (Nature, 2023)
            </em>
            , this demo mirrors that two-stage idea: start from an already-pretrained visual
            backbone rather than learning from scratch, then adapt it to a specific retinal
            screening task using only a small handful of labelled examples.
          </p>
          <p>
            In the companion training script included with this repository, adaptation is strictly
            capped at 50 labelled colour fundus images (25 Normal and 25 Diabetic Retinopathy)
            from a public dataset such as APTOS-2019, and evaluated on a held-out test split with
            accuracy and AUROC. The live web demo pairs that same screening workflow with an
            attention heatmap overlay so you can inspect which retinal regions drove each
            prediction.
          </p>
          <p>
            This project has important limits: it is trained and framed on a tiny dataset,
            considers only 2 broad classes rather than full diabetic retinopathy grading, and is
            not clinically validated. It is built purely as an educational student demonstration and
            must not be used for medical decisions.
          </p>

          <div className="border-t border-[#E2E8F0] pt-3.5 text-[12.5px] text-[#64748B]">
            <span>Paper reference: Zhou et al., Nature 622, 156–163 (2023)</span>
            <span aria-hidden="true"> · </span>
            <span>Training budget: max 50 labelled images</span>
            <span aria-hidden="true"> · </span>
            <span>Metrics: Accuracy &amp; AUROC</span>
          </div>
        </div>
      )}
    </section>
  );
}
