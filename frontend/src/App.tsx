import { useEffect, useRef, useState } from "react";
import { useForm } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import {
  Activity,
  ArrowLeft,
  ArrowRight,
  LoaderCircle,
  RotateCcw,
  Upload,
} from "lucide-react";

import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  fields,
  inputSchema,
  predict,
  type Inputs,
  type Prediction,
} from "@/lib/api";
import { PredictionResult } from "@/components/PredictionResult";
import { FileAnalysis } from "@/components/FileAnalysis";

export default function App() {
  const [page, setPage] = useState<"home" | "workbench" | "files">("home");

  if (page === "workbench") return <Workbench onHome={() => setPage("home")} />;
  if (page === "files") return <FileAnalysis onHome={() => setPage("home")} />;

  return (
    <div className="home-page">
      <header className="topbar">
        <div className="brand">
          <Activity aria-hidden="true" />
          GSTRIDE
        </div>
        <span>v1.0</span>
      </header>
      <main className="home-main">
        <section className="home-content" aria-labelledby="home-title">
          <div className="home-icon" aria-hidden="true">
            <Activity />
          </div>
          <p className="home-eyebrow">步态分析 · 跌倒风险研究</p>
          <h1 id="home-title">
            <span>基于IMU步态参数的</span>
            <span>跌倒风险研究评估软件</span>
          </h1>
          <p className="home-description">
            从步态参数出发，了解评估结果与特征解释。
          </p>
          <div className="home-actions">
            <Button
              size="lg"
              className="home-start"
              onClick={() => setPage("workbench")}
            >
              开始使用
              <ArrowRight data-icon="inline-end" aria-hidden="true" />
            </Button>
            <Button
              size="lg"
              variant="outline"
              className="home-start"
              onClick={() => setPage("files")}
            >
              <Upload data-icon="inline-start" aria-hidden="true" />
              文件分析
            </Button>
          </div>
        </section>
      </main>
    </div>
  );
}

function Workbench({ onHome }: { onHome: () => void }) {
  const titleRef = useRef<HTMLHeadingElement>(null);
  useEffect(() => titleRef.current?.focus(), []);
  const {
    register,
    handleSubmit,
    reset,
    formState: { errors },
  } = useForm<Inputs>({
    resolver: zodResolver(inputSchema),
    defaultValues: { participant_id: "" },
  });
  const [result, setResult] = useState<{
    prediction: Prediction;
    input: Inputs;
  } | null>(null);
  const [busy, setBusy] = useState(false),
    [error, setError] = useState("");
  const controller = useRef<AbortController | null>(null);
  useEffect(() => () => controller.current?.abort(), []);
  async function submit(input: Inputs) {
    controller.current?.abort();
    const request = new AbortController();
    controller.current = request;
    setBusy(true);
    setResult(null);
    setError("");
    const timer = window.setTimeout(() => request.abort(), 30000);
    try {
      const prediction = await predict(input, request.signal);
      setResult({ prediction, input });
    } catch (e) {
      setError(
        request.signal.aborted
          ? "评分超时，请稍后重试。"
          : e instanceof Error
            ? e.message
            : "评分失败，请重试。",
      );
    } finally {
      clearTimeout(timer);
      setBusy(false);
    }
  }
  function invalidSubmit() {
    setResult(null);
    setError(
      "评估失败：请检查六项步态参数，所有参数都必须填写有效数值并处于允许范围。",
    );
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
            步态评估工作台
          </h1>
          <p>输入六项步态参数，查看既往跌倒识别评分与特征解释。</p>
        </section>
        <div className="workbench">
          <section className="panel input-panel" aria-labelledby="input-title">
            <div className="panel-heading">
              <h2 id="input-title">步态参数</h2>
              <Button
                variant="outline"
                disabled={busy}
                onClick={() => {
                  reset({
                    participant_id: "demo-001",
                    ...Object.fromEntries(
                      fields.map((f) => [f.key, f.example]),
                    ),
                  } as Inputs);
                  setResult(null);
                  setError("");
                }}
              >
                填入示例
              </Button>
            </div>
            <form
              onSubmit={handleSubmit(submit, invalidSubmit)}
              onChange={() => {
                setResult(null);
                setError("");
              }}
              noValidate
            >
              <fieldset disabled={busy}>
                <div className="record">
                  <label htmlFor="participant_id">
                    记录编号 <span>（可选）</span>
                  </label>
                  <Input
                    id="participant_id"
                    placeholder="如：P001"
                    maxLength={80}
                    {...register("participant_id")}
                  />
                  {errors.participant_id && (
                    <p className="field-error">
                      {errors.participant_id.message}
                    </p>
                  )}
                </div>
                <div className="field-grid">
                  {fields.map((f) => (
                    <div className="field" key={f.key}>
                      <label htmlFor={f.key}>{f.label}</label>
                      <div className="input-wrap">
                        <Input
                          id={f.key}
                          type="number"
                          inputMode="decimal"
                          step="any"
                          min="0"
                          max={f.key === "double_support_pct" ? 100 : undefined}
                          placeholder="请输入数值"
                          aria-invalid={!!errors[f.key]}
                          aria-describedby={`${f.key}-hint ${f.key}-error`}
                          {...register(f.key, { valueAsNumber: true })}
                        />
                        <span className="unit">{f.unit}</span>
                      </div>
                      <p className="hint" id={`${f.key}-hint`}>
                        {f.hint}
                      </p>
                      <p className="field-error" id={`${f.key}-error`}>
                        {errors[f.key]?.message}
                      </p>
                    </div>
                  ))}
                </div>
                <div className="form-actions">
                  <Button type="submit" className="primary">
                    {busy ? <LoaderCircle className="spin" /> : <Activity />}
                    {busy ? "正在评估…" : "开始评估"}
                  </Button>
                  <Button
                    variant="outline"
                    type="button"
                    onClick={() => {
                      reset({
                        participant_id: "",
                        ...Object.fromEntries(fields.map((f) => [f.key, NaN])),
                      } as Inputs);
                      setResult(null);
                      setError("");
                    }}
                  >
                    <RotateCcw />
                    重置
                  </Button>
                </div>
              </fieldset>
            </form>
            {error && (
              <div className="error-banner" role="alert">
                {error}
              </div>
            )}
          </section>
          <PredictionResult
            prediction={result?.prediction}
            recordLabel={result?.input.participant_id}
            busy={busy}
            error={error}
          />
        </div>
        <div className="workflow">
          {[
            { title: "输入参数", text: "填写六项步态参数，可选填记录编号。" },
            { title: "模型评分", text: "点击“开始评估”，使用固定模型计算。" },
            { title: "结果解释", text: "查看评分及各项特征对分数的贡献。" },
          ].map((s, i) => (
            <div className="workflow-step" key={s.title}>
              <span className="step-number">{i + 1}</span>
              <div>
                <h3>{s.title}</h3>
                <p>{s.text}</p>
              </div>
              {i < 2 && <ArrowRight className="step-arrow" />}
            </div>
          ))}
        </div>
      </main>
    </>
  );
}
