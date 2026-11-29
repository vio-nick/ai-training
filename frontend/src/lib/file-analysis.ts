import { z } from "zod";
import { predictionSchema } from "@/lib/api";

export const MAX_FILE_BYTES = 10 * 1024 * 1024;

const metric = z.object({
  label: z.string().min(1),
  value: z.union([z.string(), z.number().finite()]),
  unit: z.string().optional(),
});

const analysisSchema = z.object({
  schema_version: z.literal("file_analysis_v1"),
  file_name: z.string(),
  summary: z.string(),
  records: z
    .array(
      z.object({
        title: z.string(),
        summary: z.string(),
        metrics: z.array(metric),
        prediction: predictionSchema.optional(),
        quality_status: z.enum(["pass", "fail", "needs_units"]).optional(),
      }),
    )
    .min(1),
  warnings: z.array(z.string()),
});

export type AnalysisResult = z.infer<typeof analysisSchema>;
export type IMUSettings = {
  accelerationUnit: "" | "m/s2" | "g";
  gyroscopeUnit: "" | "deg/s" | "rad/s";
};

export async function getUploadConfig(
  signal: AbortSignal,
): Promise<{ requires_access_code: boolean }> {
  const response = await fetch("/api/files/config", {
    signal,
    cache: "no-store",
  });
  if (!response.ok) throw new Error("上传服务暂不可用，请刷新页面重试。");
  const result = z
    .object({ requires_access_code: z.boolean() })
    .safeParse(await response.json());
  if (!result.success) throw new Error("上传服务配置不兼容，请联系管理员。");
  return result.data;
}

export async function analyzeFile(
  file: File,
  signal: AbortSignal,
  accessToken?: string,
  settings?: IMUSettings,
): Promise<AnalysisResult> {
  const body = new FormData();
  body.append("file", file);
  let response: Response;
  try {
    response = await fetch("/api/files/analyze", {
      method: "POST",
      headers: {
        ...(accessToken ? { Authorization: `Bearer ${accessToken}` } : {}),
        ...(settings?.accelerationUnit
          ? { "X-IMU-Acceleration-Unit": settings.accelerationUnit }
          : {}),
        ...(settings?.gyroscopeUnit
          ? { "X-IMU-Gyroscope-Unit": settings.gyroscopeUnit }
          : {}),
      },
      body,
      signal,
    });
  } catch (error) {
    if (signal.aborted) throw error;
    throw new Error("无法连接文件分析服务，请确认后端已启动后重试。");
  }
  let data: unknown;
  try {
    data = await response.json();
  } catch {
    throw new Error("文件分析服务未返回有效数据，请稍后重试。");
  }
  if (!response.ok) {
    const detail = (data as { detail?: unknown } | null)?.detail;
    throw new Error(
      typeof detail === "string" ? detail : "文件分析失败，请检查文件后重试。",
    );
  }
  const parsed = analysisSchema.safeParse(data);
  if (!parsed.success)
    throw new Error("分析结果格式不兼容，请联系后端检查文件分析接口。");
  return parsed.data;
}
