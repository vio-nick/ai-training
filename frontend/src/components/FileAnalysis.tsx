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
import {
  analyzeFile,
  getUploadConfig,
  MAX_FILE_BYTES,
  type AnalysisResult,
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
      const response = await analyzeFile(file, request.signal, token);
      if (!request.signal.aborted) setResult(response);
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
              每次上传一个文件，单个文件不超过 10 MiB。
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
                  已完成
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
                  {result.records.map((record, index) => (
                    <article className="analysis-record" key={index}>
                      <h3>{record.title}</h3>
                      <p className="hint">{record.summary}</p>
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
                    </article>
                  ))}
                </>
              )}
            </div>
          </section>
        </div>
      </main>
    </>
  );
}
