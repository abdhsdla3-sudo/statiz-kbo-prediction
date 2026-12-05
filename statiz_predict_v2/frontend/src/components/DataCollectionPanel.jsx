import Spinner from "./Spinner.jsx";

export default function DataCollectionPanel({ form, setForm, onCollect, running }) {
  const update = (key, value) => setForm((prev) => ({ ...prev, [key]: value }));

  return (
    <section className="panel">
      <div className="panel-heading">
        <div>
          <h2>데이터 수집</h2>
          <p>데이터 수집 날짜는 과거 데이터 범위입니다.</p>
        </div>
      </div>

      <div className="segmented" role="group" aria-label="수집 방식">
        <button
          type="button"
          className={form.collectType === "recent" ? "active" : ""}
          onClick={() => update("collectType", "recent")}
        >
          최근 데이터 갱신
        </button>
        <button
          type="button"
          className={form.collectType === "full" ? "active" : ""}
          onClick={() => update("collectType", "full")}
        >
          전체 수집
        </button>
      </div>

      {form.collectType === "full" ? (
        <div className="field-grid two">
          <label>
            <span>시작일</span>
            <input type="date" value={form.collectStartDate} onChange={(event) => update("collectStartDate", event.target.value)} />
          </label>
          <label>
            <span>종료일</span>
            <input type="date" value={form.collectEndDate} onChange={(event) => update("collectEndDate", event.target.value)} />
          </label>
        </div>
      ) : (
        <div className="field-grid two">
          <label>
            <span>최근 갱신 기준일</span>
            <input type="date" value={form.recentTargetDate} onChange={(event) => update("recentTargetDate", event.target.value)} />
          </label>
          <label>
            <span>lookback days</span>
            <input
              type="number"
              min="1"
              max="365"
              value={form.lookbackDays}
              onChange={(event) => update("lookbackDays", Number(event.target.value))}
            />
          </label>
        </div>
      )}

      <p className="hint">예측 전 최신 데이터 갱신을 권장합니다.</p>

      <button type="button" className="primary-button" onClick={onCollect} disabled={running}>
        {running ? <Spinner label="수집 실행 중" /> : "데이터 수집 실행"}
      </button>
    </section>
  );
}
