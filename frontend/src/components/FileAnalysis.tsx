import { useEffect, useRef, useState } from "react";
import {
  Activity,
  ArrowLeft,
  Check,
  FileText,
  LoaderCircle,
  Upload,
  X,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { PredictionResult } from "@/components/PredictionResult";
import {
  analyzeFile,
  getUploadConfig,
  MAX_FILE_BYTES,
  type AnalysisResult,
  type IMUSettings,
} from "@/lib/file-analysis";

export function FileAnalysis({ onHome }: { onHome: () => void }) {
  const titleRef = useRef<HTMLHeadingElement>(null);
  const controller = useRef<AbortController | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [accessToken, setAccessToken] = useState("");
  const [requiresCode, setRequiresCode] = useState<boolean | null>(null);
  const [configError, setConfigError] = useState("");
  const [selectedRecord, setSelectedRecord] = useState(0);
  const [settings, setSettings] = useState<IMUSettings>({
    accelerationUnit: "",
    gyroscopeUnit: "",
  });
  const record = result?.records[selectedRecord];

  function changeSettings(next: IMUSettings) {
    setSettings(next);
    setResult(null);
    setSelectedRecord(0);
    setError("");
  }

  useEffect(() => {
    titleRef.current?.focus();
    const configRequest = new AbortController();
    const timer = window.setTimeout(() => {
      configRequest.abort();
      setConfigError("上传服务暂不可用，请刷新页面重试。");
    }, 10000);
    getUploadConfig(configRequest.signal)
      .then((config) => {
        if (!configRequest.signal.aborted)
          setRequiresCode(config.requires_access_code);
      })
      .catch(() => {
        if (!configRequest.signal.aborted)
          setConfigError("上传服务暂不可用，请刷新页面重试。");
      })
      .finally(() => window.clearTimeout(timer));
    return () => {
      configRequest.abort();
      window.clearTimeout(timer);
      controller.current?.abort();
      controller.current = null;
    };
  }, []);

  function selectFile(next: File | null) {
    setResult(null);
    setSelectedRecord(0);
    setError("");
    setFile(null);
    if (!next) return;
    if (next.size === 0 || next.size > MAX_FILE_BYTES) {
      setError(
        next.size === 0
          ? "文件为空，请选择有内容的文件。"
          : "文件不能超过 10 MiB，请重新选择。",
      );
      return;
    }
    setFile(next);
  }

  async function submit() {
    if (
      !file ||
      busy ||
      requiresCode === null ||
      (requiresCode && !accessToken.trim())
    )
      return;
    const request = new AbortController();
    controller.current = request;
    setBusy(true);
    setResult(null);
    setError("");
    const timer = window.setTimeout(() => request.abort(), 120000);
    try {
      const token = requiresCode ? accessToken.trim() : undefined;
      setAccessToken("");
      const response = await analyzeFile(file, request.signal, token, settings);
      if (!request.signal.aborted) {
        setSelectedRecord(0);
        setResult(response);
      }
    } catch (cause) {
      if (controller.current !== request) return;
      setError(
        request.signal.aborted
          ? "分析超时，请稍后重试。"
          : cause instanceof Error
            ? cause.message
            : "分析失败，请重试。",
      );
    } finally {
      window.clearTimeout(timer);
      if (controller.current === request) {
        controller.current = null;
        setBusy(false);
      }
    }
  }

  function cancel() {
    controller.current?.abort();
    controller.current = null;
    setBusy(false);
    setError("已取消本次请求，可重新提交。服务端可能仍在处理文件。");
  }

  return (
    <>
      <header className="topbar">
        <div className="brand">
          <Activity aria-hidden="true" />
          GSTRIDE
        </div>
        <Button variant="ghost" onClick={onHome}>
          <ArrowLeft data-icon="inline-start" aria-hidden="true" />
          返回首页
        </Button>
      </header>
      <main>
        <section className="intro">
          <h1 ref={titleRef} tabIndex={-1}>
            文件分析
          </h1>
          <p>上传文件，查看分析结果。</p>
        </section>
        <div className="workbench file-workbench">
          <section className="panel input-panel" aria-labelledby="upload-title">
            <div className="panel-heading">
              <h2 id="upload-title">上传文件</h2>
            </div>
            <p className="file-guidance" id="file-help">
              每次上传一个文件，单个文件不超过 10 MiB（约 10.49 MB）。
            </p>
            <p className="hint file-format-help">
              支持六参数 CSV / JSON，以及 t、ch、ax…gz 格式的双脚 IMU
              CSV。原始数据按左右脚分别检查和评分，每次采集最长 10 分钟。
            </p>
            <p className="hint file-format-help">
              原始 IMU 单位假设：未声明时，加速度默认按 m/s²、角速度默认按 °/s
              处理，上传后直接分析；文件头声明单位时优先读取。
            </p>
            <form
              onSubmit={(event) => {
                event.preventDefault();
                void submit();
              }}
            >
              <fieldset disabled={busy}>
                {requiresCode && (
                  <div className="record upload-access">
                    <label htmlFor="upload-access">上传访问码</label>
                    <Input
                      id="upload-access"
                      type="password"
                      autoComplete="off"
                      spellCheck={false}
                      maxLength={256}
                      value={accessToken}
                      onChange={(event) => {
                        setAccessToken(event.target.value);
                        setError("");
                      }}
                      aria-describedby="upload-access-help"
                      placeholder="请输入管理员提供的访问码"
                    />
                    <p className="hint" id="upload-access-help">
                      访问码仅用于本次提交，提交后清空。
                    </p>
                  </div>
                )}
                <label className="file-picker" htmlFor="analysis-file">
                  <Upload aria-hidden="true" />
                  <span>选择文件</span>
                </label>
                <input
                  className="file-input"
                  id="analysis-file"
                  type="file"
                  aria-describedby="file-help"
                  onChange={(event) => {
                    selectFile(event.target.files?.[0] ?? null);
                    event.target.value = "";
                  }}
                />
                {file && (
                  <div className="selected-file">
                    <FileText aria-hidden="true" />
                    <div>
                      <strong>{file.name}</strong>
                      <p>{(file.size / 1024).toFixed(1)} KiB</p>
                    </div>
                    <Button
                      type="button"
                      variant="ghost"
                      aria-label="移除文件"
                      onClick={() => selectFile(null)}
                    >
                      <X aria-hidden="true" />
                    </Button>
                  </div>
                )}
                <details className="imu-settings">
                  <summary>原始 IMU 采集设置（六参数文件无需填写）</summary>
                  <p className="hint">
                    通常无需修改。自动读取文件头单位，未声明时使用 m/s² 和
                    °/s；设备使用其他单位时可在这里指定。
                  </p>
                  <div className="imu-unit-fields">
                    <label htmlFor="imu-acc-unit">加速度单位</label>
                    <select
                      id="imu-acc-unit"
                      value={settings.accelerationUnit}
                      onChange={(event) =>
                        changeSettings({
                          ...settings,
                          accelerationUnit: event.target
                            .value as IMUSettings["accelerationUnit"],
                        })
                      }
                    >
                      <option value="">自动（文件声明优先，默认 m/s²）</option>
                      <option value="m/s2">m/s²</option>
                      <option value="g">g（重力加速度）</option>
                    </select>
                    <label htmlFor="imu-gyr-unit">角速度单位</label>
                    <select
                      id="imu-gyr-unit"
                      value={settings.gyroscopeUnit}
                      onChange={(event) =>
                        changeSettings({
                          ...settings,
                          gyroscopeUnit: event.target
                            .value as IMUSettings["gyroscopeUnit"],
                        })
                      }
                    >
                      <option value="">自动（文件声明优先，默认 °/s）</option>
                      <option value="deg/s">°/s（度每秒）</option>
                      <option value="rad/s">rad/s（弧度每秒）</option>
                    </select>
                  </div>
                </details>
                <div className="form-actions">
                  <Button
                    type="submit"
                    disabled={
                      !file ||
                      busy ||
                      requiresCode === null ||
                      (requiresCode && !accessToken.trim())
                    }
                  >
                    {busy ? (
                      <LoaderCircle
                        data-icon="inline-start"
                        className="spin"
                        aria-hidden="true"
                      />
                    ) : (
                      <Upload data-icon="inline-start" aria-hidden="true" />
                    )}
                    {busy ? "正在上传并分析…" : "上传并分析"}
                  </Button>
                </div>
              </fieldset>
            </form>
            {busy && (
              <Button
                className="cancel-analysis"
                variant="outline"
                onClick={cancel}
              >
                取消请求
              </Button>
            )}
            {(error || configError) && (
              <p className="error-banner" role="alert">
                {error || configError}
              </p>
            )}
          </section>
          <section
            className="panel result-panel"
            aria-labelledby="analysis-title"
            aria-busy={busy}
          >
            <div className="panel-heading">
              <h2 id="analysis-title">分析结果</h2>
              {result && (
                <span className="completed">
                  <Check size={15} aria-hidden="true" />
                  已处理
                </span>
              )}
            </div>
            <div aria-live="polite" className="file-results">
              {!result ? (
                <div className="empty">
                  <div className="empty-icon">
                    {busy ? (
                      <LoaderCircle className="spin" aria-hidden="true" />
                    ) : (
                      <FileText aria-hidden="true" />
                    )}
                  </div>
                  <h3>
                    {busy ? "正在分析" : error ? "尚无分析结果" : "等待上传"}
                  </h3>
                  <p>
                    {busy
                      ? "文件正在上传或处理，请稍候。"
                      : "选择文件并提交后，在这里查看结果。"}
                  </p>
                </div>
              ) : (
                <>
                  <p className="analysis-summary">{result.summary}</p>
                  <p className="hint">文件：{result.file_name}</p>
                  {result.warnings.map((warning, index) => (
                    <p key={index} className="disclaimer file-warning">
                      {warning}
                    </p>
                  ))}
                  {result.records.length > 1 && (
                    <div className="record-selector">
                      <label htmlFor="analysis-record-select">
                        查看记录 / 通道
                      </label>
                      <select
                        id="analysis-record-select"
                        value={selectedRecord}
                        onChange={(event) =>
                          setSelectedRecord(Number(event.target.value))
                        }
                      >
                        {result.records.map((item, index) => (
                          <option key={index} value={index}>
                            {item.title}
                          </option>
                        ))}
                      </select>
                    </div>
                  )}
                  {record && (
                    <article className="analysis-record">
                      <h3>{record.title}</h3>
                      <p className="hint">{record.summary}</p>
                      {record.prediction ? (
                        <>
                          <PredictionResult
                            prediction={record.prediction}
                            recordLabel={
                              record.prediction.participant_id || record.title
                            }
                            embedded
                            showDisclaimer={false}
                          />
                          <details className="record-metadata">
                            <summary>查看文件与采集信息</summary>
                            <dl className="analysis-metrics">
                              {record.metrics.map((metric, index) => (
                                <div key={index}>
                                  <dt>{metric.label}</dt>
                                  <dd>
                                    {metric.value}
                                    {metric.unit ? ` ${metric.unit}` : ""}
                                  </dd>
                                </div>
                              ))}
                            </dl>
                          </details>
                        </>
                      ) : (
                        <>
                          {record.quality_status && (
                            <p className="quality-message" role="status">
                              {record.quality_status === "needs_units"
                                ? "待确认采集单位 · 尚未评分"
                                : "采集质量未通过 · 尚未评分"}
                            </p>
                          )}
                          <dl className="analysis-metrics">
                            {record.metrics.map((metric, metricIndex) => (
                              <div key={metricIndex}>
                                <dt>{metric.label}</dt>
                                <dd>
                                  {metric.value}
                                  {metric.unit ? ` ${metric.unit}` : ""}
                                </dd>
                              </div>
                            ))}
                          </dl>
                        </>
                      )}
                    </article>
                  )}
                </>
              )}
            </div>
          </section>
        </div>
      </main>
    </>
  );
}
