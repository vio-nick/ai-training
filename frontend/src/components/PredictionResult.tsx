import { useId } from "react";
import { Activity, Check } from "lucide-react";
import { fields, type Prediction } from "@/lib/api";
import {
  BarChart,
  Bar,
  Cell,
  XAxis,
  YAxis,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
} from "recharts";

const parameterNumber = new Intl.NumberFormat("zh-CN", {
  maximumFractionDigits: 3,
  useGrouping: false,
});

export function PredictionResult({
  prediction,
  recordLabel,
  busy = false,
  error = "",
  embedded = false,
  showDisclaimer = true,
}: {
  prediction?: Prediction;
  recordLabel?: string | null;
  busy?: boolean;
  error?: string;
  embedded?: boolean;
  showDisclaimer?: boolean;
}) {
  const titleId = useId();
  const data = prediction?.feature_contributions.map((c) => ({
    ...c,
    name: fields.find((f) => f.key === c.feature)?.label ?? c.display_name,
    score: c.contribution_probability_percent,
  }));

  const content = (
    <>
      {showDisclaimer && (
        <p className="disclaimer">
          此结果是基于六项步态参数的研究分数，仅用于研究与技术演示，不能预测未来跌倒，不能用于诊断、筛查或医疗决策。
        </p>
      )}
      <div aria-live="polite">
        {error && (
          <p className="result-error" role="alert">
            {error}
          </p>
        )}
        {busy && <p className="stale">正在计算本次评分，请稍候…</p>}
        {!prediction ? (
          <div className="empty">
            <div className="empty-icon">
              <Activity />
            </div>
            <h3>{busy ? "正在评估" : error ? "评估失败" : "等待评估"}</h3>
            <p>
              {busy
                ? "模型正在计算评分与特征贡献。"
                : error
                  ? "请修正输入或稍后重试。"
                  : "完成参数输入后开始评估。"}
            </p>
          </div>
        ) : (
          <div className="score-block">
            <p className="score-label">既往跌倒识别评分</p>
            <div className="score-line">
              <strong>
                {prediction.predicted_probability_percent.toFixed(1)}
                <small>%</small>
              </strong>
              <span className={`level ${prediction.risk_level}`}>
                {prediction.risk_level_display}分组
              </span>
            </div>
            <div className="score-track">
              <span
                style={{
                  left: `${prediction.predicted_probability_percent}%`,
                }}
              />
            </div>
            <div className="scale-labels">
              <span>0%</span>
              <span>30%</span>
              <span>70%</span>
              <span>100%</span>
            </div>
            <p className="hint">
              分组仅用于研究展示，不代表未来跌倒或骨折概率。
            </p>
          </div>
        )}
      </div>
      <div className="contribution">
        <h2>特征贡献</h2>
        {!data ? (
          <div className="chart-empty">
            <div className="zero-line" />
            <p>评估后展示各项参数对本次分数的影响。</p>
          </div>
        ) : (
          <>
            <p className="hint">青色降低评分，橙色提高评分；单位为百分点。</p>
            <div
              className="chart"
              role="img"
              aria-label="六项参数对评分的贡献图"
            >
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={data}
                  layout="vertical"
                  margin={{ left: 0, right: 30, top: 15, bottom: 5 }}
                >
                  <XAxis
                    type="number"
                    tickFormatter={(v) => `${v > 0 ? "+" : ""}${v}`}
                    axisLine={false}
                    tickLine={false}
                    fontSize={12}
                  />
                  <YAxis
                    type="category"
                    dataKey="name"
                    width={116}
                    axisLine={false}
                    tickLine={false}
                    fontSize={12}
                  />
                  <ReferenceLine x={0} stroke="#ccd7df" />
                  <Tooltip
                    formatter={(value) => [
                      `${Number(value).toFixed(2)} 个百分点`,
                      "贡献",
                    ]}
                    cursor={{ fill: "#f4f7f9" }}
                  />
                  <Bar
                    dataKey="score"
                    barSize={14}
                    radius={3}
                    isAnimationActive={false}
                  >
                    {data.map((d) => (
                      <Cell
                        key={d.feature}
                        fill={d.score > 0 ? "#c78148" : "#168e98"}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
            <details>
              <summary>查看本次输入与贡献明细</summary>
              <table>
                <thead>
                  <tr>
                    <th>参数</th>
                    <th>输入</th>
                    <th>贡献（百分点）</th>
                  </tr>
                </thead>
                <tbody>
                  {data.map((d) => (
                    <tr key={d.feature}>
                      <td>{d.name}</td>
                      <td
                        title={d.value === null ? undefined : String(d.value)}
                      >
                        {d.value === null
                          ? "未提供"
                          : parameterNumber.format(d.value)}{" "}
                        {d.unit}
                      </td>
                      <td>
                        {d.score > 0 ? "+" : ""}
                        {d.score.toFixed(2)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="hint">参数最多显示三位小数，评分使用原始精度。</p>
            </details>
            <p className="hint explanation">
              基准分数{" "}
              {(
                prediction!.feature_contribution_baseline_probability * 100
              ).toFixed(1)}
              % 加上各项贡献得到本次评分。贡献表示模型关联，不是因果效应。
            </p>
            <div className="metadata">
              <span>记录：{recordLabel || "未填写"}</span>
              <span>
                {prediction!.model_name} · {prediction!.data_version}
              </span>
            </div>
          </>
        )}
      </div>
    </>
  );
  if (embedded) return <div className="prediction-result">{content}</div>;
  return (
    <section
      className="panel result-panel"
      aria-labelledby={titleId}
      aria-busy={busy}
    >
      <div className="panel-heading">
        <h2 id={titleId}>评估结果</h2>
        {prediction && !busy && !error && (
          <span className="completed">
            <Check size={15} aria-hidden="true" />
            已完成
          </span>
        )}
      </div>
      {content}
    </section>
  );
}
