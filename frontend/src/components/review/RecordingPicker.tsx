'use client';
import { useRef } from 'react';
import { FileVideo } from 'lucide-react';

interface Props {
  fileName?: string;
  onPick: (file: File) => void;
}

export default function RecordingPicker({ fileName, onPick }: Props) {
  const inputRef = useRef<HTMLInputElement>(null);

  return (
    <div className="flex items-center gap-3 flex-wrap">
      <button
        onClick={() => inputRef.current?.click()}
        className="flex items-center gap-2 px-4 py-2 bg-accent hover:opacity-90 text-white rounded text-sm font-medium transition-opacity"
      >
        <FileVideo className="w-4 h-4" />
        {fileName ? 'Choose a different file' : 'Choose video file'}
      </button>
      {fileName && <span className="text-sm text-ink-soft truncate max-w-xs">{fileName}</span>}
      <input
        ref={inputRef}
        type="file"
        accept="video/*"
        className="hidden"
        onChange={(e) => {
          const file = e.target.files?.[0];
          if (file) onPick(file);
        }}
      />
    </div>
  );
}
