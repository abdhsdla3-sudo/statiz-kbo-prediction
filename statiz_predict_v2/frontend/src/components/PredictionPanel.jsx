import Spinner from "./Spinner.jsx";
import { submissionDownloadUrl } from "../lib/api.js";

export default function PredictionPanel({
  predictDate,
  setPredictDate,
  predictLookbackDays,
  setPredictLookbackDays,
  scenarios,
  selectedScenario,
  setSelectedScenario,
  onPredict,
  onSubmit,
  onScheduleAutoSubmit,
  onCancelAutoSubmit,
  onReload,
  running,
  submitting,
  submissionExists,
  submissionStatus,
  autoSubmitTask,
}) {
  const selectedScenarioInfo = scenarios.find((scenario) => scenario.scenario === selectedScenario);
  const statusState = submissionStatus?.state || "not_submitted";
  const submittedGames = submissionStatus?.submitted_games ?? 0;
  const totalGames = submissionStatus?.total_games ?? 0;
  const statusDetail =
    totalGames > 0
      ? `${submittedGames}/${totalGames} 경기 제출`
      : submissionStatus?.exists
        ? "제출 로그 있음"
        : "제출 로그 없음";
  const lastUpdated = submissionStatus?.last_updated
    ? new Date(submissionStatus.last_updated).toLocaleString("ko-KR")
    : null;
  const autoSubmitRunAt = autoSubmitTask?.run_at ? new Date(autoSubmitTask.run_at).toLocaleString("ko-KR") : null;

  return (
    <section className="panel">
      <div className="panel-heading">
        <div>
          <h2>승부 예측</h2>
          <p>예측 타겟 날짜는 실제 경기 예측 날짜입니다.</p>
        </div>
      </div>

      <div className="field-grid predict-row">
        <label>
          <span>예측 타겟 경기 날짜</span>
          <input type="date" value={predictDate} onChange={(event) => setPredictDate(event.target.value)} />
        </label>
        <label>
          <span>모델 시나리오</span>
          <select value={selectedScenario} onChange={(event) => setSelectedScenario(event.target.value)}>
            {scenarios.map((scenario) => (
              <option key={scenario.scenario} value={scenario.scenario}>
                {scenario.scenario} · {scenario.feature_selection?.method || "unknown"}
                {scenario.feature_selection?.max_features ? ` ${scenario.feature_selection.max_features}` : ""}
              </option>
            ))}
          </select>
        </label>
        <label>
          <span>prediction lookback days</span>
          <input
            type="number"
            min="1"
            max="365"
            value={predictLookbackDays}
            onChange={(event) => setPredictLookbackDays(Number(event.target.value))}
          />
        </label>
        <button type="button" className="primary-button" onClick={onPredict} disabled={running}>
          {running ? <Spinner label="예측 실행 중" /> : "예측 실행"}
        </button>
        <button type="button" className="secondary-button" onClick={onReload}>
          결과 새로고침
        </button>
      </div>

      <div className="download-row">
        <span className={submissionExists ? "file-state ready" : "file-state missing"}>
          {submissionExists ? "제출 파일 준비됨" : "제출 파일 없음"}
        </span>
        <span className={`submission-state ${statusState}`}>
          {submissionStatus?.label || "미제출"}
          <small>{statusDetail}</small>
        </span>
        <a
          className={`download-button ${submissionExists ? "" : "disabled"}`}
          href={submissionExists ? submissionDownloadUrl(predictDate, selectedScenario) : undefined}
          aria-disabled={!submissionExists}
        >
          submission CSV 다운로드
        </a>
        <button
          type="button"
          className="submit-button"
          onClick={onSubmit}
          disabled={!submissionExists || running || submitting}
        >
          {submitting ? <Spinner label="제출 중" /> : "API 제출"}
        </button>
      </div>
      {lastUpdated ? <p className="submission-log-note">마지막 제출 확인: {lastUpdated}</p> : null}
      <div className="auto-submit-row">
        <div className={`auto-submit-status ${autoSubmitTask?.status || "idle"}`}>
          <strong>{autoSubmitTask ? "자동 제출 예약됨" : "자동 제출 미예약"}</strong>
          <span>
            {autoSubmitRunAt
              ? `${autoSubmitRunAt} 실행`
              : "경기 시작 20분 전에 제출하도록 예약할 수 있습니다."}
          </span>
        </div>
        {autoSubmitTask ? (
          <button type="button" className="secondary-button" onClick={onCancelAutoSubmit}>
            예약 취소
          </button>
        ) : (
          <button
            type="button"
            className="secondary-button"
            onClick={onScheduleAutoSubmit}
            disabled={!submissionExists || running || submitting}
          >
            20분 전 자동 제출 예약
          </button>
        )}
      </div>
      {selectedScenarioInfo ? (
        <div className="scenario-info">
          <span>선택 모델: {selectedScenarioInfo.best_model} / {selectedScenarioInfo.best_candidate}</span>
          <span>변수 선택: {selectedScenarioInfo.feature_selection?.method}</span>
          <span>선택 변수: {selectedScenarioInfo.feature_selection?.selected_columns}</span>
          <span>검증 정확도: {Number(selectedScenarioInfo.mean_accuracy || 0).toFixed(4)}</span>
          <span>logloss: {Number(selectedScenarioInfo.mean_logloss || 0).toFixed(4)}</span>
        </div>
      ) : null}
    </section>
  );
}
