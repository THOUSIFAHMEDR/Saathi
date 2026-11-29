import { useCallback, useEffect, useRef, useState } from "react";
import type { PermissionStateStatus } from "../types";

export function useCamera() {
  const isSupported =
    typeof navigator !== "undefined" && Boolean(navigator.mediaDevices?.getUserMedia);

  const [permission, setPermission] = useState<PermissionStateStatus>(
    isSupported ? "prompt" : "unavailable",
  );
  const [isStreamActive, setIsStreamActive] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const startedAtRef = useRef<number>(0);

  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setIsStreamActive(false);
  }, []);

  useEffect(() => {
    return () => {
      stopCamera();
    };
  }, [stopCamera]);

  const startCamera = useCallback(async (): Promise<{ ok: boolean; error?: string }> => {
    if (!isSupported) {
      const msg = "Camera access is unavailable in this browser.";
      setPermission("unavailable");
      setCameraError(msg);
      return { ok: false, error: msg };
    }

    setCameraError(null);
    if (streamRef.current && streamRef.current.active) {
      setIsStreamActive(true);
      return { ok: true };
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: { ideal: "environment" },
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      });
      streamRef.current = stream;
      startedAtRef.current = Date.now();
      setPermission("granted");
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play().catch(() => undefined);
      }
      setIsStreamActive(true);
      return { ok: true };
    } catch (err) {
      stopCamera();
      const domErr = err as DOMException;
      let msg: string;
      if (domErr?.name === "NotAllowedError" || domErr?.name === "PermissionDeniedError") {
        setPermission("denied");
        msg = "Camera permission was denied. Please allow camera access in your browser settings.";
      } else if (domErr?.name === "NotFoundError" || domErr?.name === "DevicesNotFoundError") {
        setPermission("unavailable");
        msg = "No camera device was found on this device.";
      } else {
        msg = `Could not open camera: ${domErr?.message || "Unknown error"}`;
      }
      setCameraError(msg);
      return { ok: false, error: msg };
    }
  }, [isSupported, stopCamera]);

  const captureFrameBlob = useCallback(async (): Promise<Blob> => {
    const video = videoRef.current;
    if (!video || !streamRef.current || !streamRef.current.active) {
      throw new Error("Camera is not active. Start or resume awareness first.");
    }

    // Allow freshly opened real webcam frames time for auto-exposure & metadata readiness
    const elapsedSinceStart = Date.now() - startedAtRef.current;
    if (elapsedSinceStart < 350 && video.readyState >= 2 && video.videoWidth > 0) {
      await new Promise((r) => window.setTimeout(r, 350 - elapsedSinceStart));
    } else if (video.videoWidth === 0 || video.readyState < 2) {
      for (let i = 0; i < 10; i += 1) {
        if (video.videoWidth > 0 && video.readyState >= 2) break;
        await new Promise((r) => window.setTimeout(r, 80));
      }
    }

    const width = video.videoWidth || 640;
    const height = video.videoHeight || 480;
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      throw new Error("Could not initialize frame capture canvas.");
    }
    ctx.drawImage(video, 0, 0, width, height);

    return new Promise<Blob>((resolve, reject) => {
      canvas.toBlob(
        (blob) => {
          if (!blob) {
            reject(new Error("Failed to encode live camera frame."));
            return;
          }
          resolve(blob);
        },
        "image/jpeg",
        0.9,
      );
    });
  }, []);

  return {
    videoRef,
    isSupported,
    permission,
    isStreamActive,
    cameraError,
    startCamera,
    stopCamera,
    captureFrameBlob,
  };
}
