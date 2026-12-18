import { useRef, useState } from "react";
import type { ChangeEvent, DragEvent } from "react";
import { Upload } from "lucide-react";

interface UploadBoxProps {
  disabled?: boolean;
  onFileSelected: (file: File) => void;
  hasImage: boolean;
}

export function UploadBox({ disabled = false, onFileSelected, hasImage }: UploadBoxProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const openPicker = () => {
    if (!disabled) {
      inputRef.current?.click();
    }
  };

  const handleChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file) {
      onFileSelected(file);
    }
    // Reset so re-selecting the same filename still triggers onChange
    event.target.value = "";
  };

  const handleDragOver = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    if (!disabled) {
      setIsDragging(true);
    }
  };

  const handleDragLeave = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);
    if (disabled) {
      return;
    }
    const file = event.dataTransfer.files?.[0];
    if (file) {
      onFileSelected(file);
    }
  };

  return (
    <div
      role="button"
      tabIndex={disabled ? -1 : 0}
      aria-label="Upload a colour retinal fundus image in JPG or PNG format"
      aria-disabled={disabled}
      onClick={openPicker}
      onKeyDown={(event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          openPicker();
        }
      }}
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
      className={[
        "group relative w-full rounded-xl border border-dashed transition-colors duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#2563EB] focus-visible:ring-offset-2",
        hasImage ? "px-6 py-5" : "px-6 py-12",
        disabled
          ? "cursor-not-allowed border-[#E2E8F0] bg-[#F8FAFC] opacity-60"
          : isDragging
            ? "border-[#2563EB] bg-[#2563EB]/[0.04]"
            : "border-[#CBD5E1] bg-white hover:border-[#2563EB]/70 hover:bg-[#F8FAFC]",
      ].join(" ")}
    >
      <input
        ref={inputRef}
        type="file"
        accept="image/jpeg,image/png,.jpg,.jpeg,.png"
        className="sr-only"
        onChange={handleChange}
        disabled={disabled}
      />

      <div className="flex flex-col items-center justify-center text-center gap-2.5">
        <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-[#F1F5F9] text-[#475569] transition-colors group-hover:bg-[#2563EB]/10 group-hover:text-[#2563EB]">
          <Upload className="h-5 w-5" aria-hidden="true" />
        </div>
        <div className="space-y-1">
          <p className="text-[15px] font-medium text-[#0F172A]">
            {hasImage
              ? "Drop a different retinal image or click to replace"
              : "Drop a colour retinal fundus image here, or click to browse"}
          </p>
          <p className="text-[13px] text-[#64748B]">
            JPG or PNG <span aria-hidden="true">·</span> Up to 6 MB
          </p>
        </div>
      </div>
    </div>
  );
}
