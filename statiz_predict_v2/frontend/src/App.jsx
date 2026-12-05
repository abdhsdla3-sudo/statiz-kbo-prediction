import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Alert from "./components/Alert.jsx";
import DataCollectionPanel from "./components/DataCollectionPanel.jsx";
import LogPanel from "./components/LogPanel.jsx";
import PredictionPanel from "./components/PredictionPanel.jsx";
import PredictionTable from "./components/PredictionTable.jsx";
import SummaryCards from "./components/SummaryCards.jsx";
import {
  cancelAutoSubmit,
  getAutoSubmits,
  getHealth,
  getJob,
  getPredictions,
  getScenarios,
  scheduleAutoSubmit,
  startCollect,
  startPredict,
  startSubmit,
} from "./lib/api.js";

const today = new Date().toISOString().slice(0, 10);
const preferredScenario = "enhanced_fs_mi100_plus_lineup_acc";

export default function App() {
  const [health, setHealth] = useState(null);
  const [alert, setAlert] = useState(null);
  const [collectionForm, setCollectionForm] = useState({
    collectType: "recent",
    collectStartDate: "2023-04-01",
    collectEndDate: today,
    recentTargetDate: today,
    lookbackDays: 14,
  });
  const [predictDate, setPredictDate] = useState(today);
  const [predictLookbackDays, setPredictLookbackDays] = useState(14);
  const [scenarios, setScenarios] = useState([]);
  const [selectedScenario, setSelectedScenario] = useState("");
  const [jobs, setJobs] = useState([]);
  const [activeJobId, setActiveJobId] = useState(null);
  const [autoSubmits, setAutoSubmits] = useState([]);
  const [predictions, setPredictions] = useState({
    rows: [],
    summary: {},
    submission_exists: false,
    submission_status: null,
  });
  const pollingRef = useRef(null);

  const activeJob = useMemo(() => jobs.find((job) => job.id === activeJobId), [jobs, activeJobId]);
  const running = activeJob?.status === "running" || activeJob?.status === "queued";
  const activeAutoSubmit = useMemo(
    () =>
      autoSubmits.find(
        (item) =>
          item.target_date === predictDate &&
          (item.scenario || "") === (selectedScenario || "") &&
          !["cancelled", "success", "failed"].includes(item.status),
      ),
    [autoSubmits, predictDate, selectedScenario],
  );

  const refreshPredictions = useCallback(async () => {
    if (!predictDate) return;
    try {
      const result = await getPredictions(predictDate, selectedScenario);
      setPredictions(result);
      if (!result.exists) {
        setAlert({ type: "info", message: result.message });
      }
    } catch (error) {
      setAlert({ type: "error", message: error.message });
    }
  }, [predictDate, selectedScenario]);

  const refreshAutoSubmits = useCallback(async () => {
    try {
      const result = await getAutoSubmits();
      setAutoSubmits(result.auto_submits || []);
    } catch (error) {
      setAlert({ type: "error", message: error.message });
    }
  }, []);

  const pollJob = useCallback(
    (jobId) => {
      if (pollingRef.current) window.clearInterval(pollingRef.current);
      pollingRef.current = window.setInterval(async () => {
        try {
          const job = await getJob(jobId);
          setJobs((prev) => [job, ...prev.filter((item) => item.id !== job.id)]);
          if (job.status === "success" || job.status === "failed") {
            window.clearInterval(pollingRef.current);
            pollingRef.current = null;
            setAlert({
              type: job.status === "success" ? "success" : "error",
              message: job.status === "success" ? "작업이 완료되었습니다." : job.error || "작업이 실패했습니다.",
            });
            if (job.kind === "predict" && job.status === "success") {
              refreshPredictions();
            }
            if (job.kind === "submit" && job.status === "success") {
              refreshPredictions();
            }
          }
        } catch (error) {
          window.clearInterval(pollingRef.current);
          pollingRef.current = null;
          setAlert({ type: "error", message: error.message });
        }
      }, 1200);
    },
    [refreshPredictions],
  );

  useEffect(() => {
    getHealth()
      .then(setHealth)
      .catch((error) => setAlert({ type: "error", message: `백엔드 연결 실패: ${error.message}` }));
    getScenarios()
      .then((result) => {
        const items = result.scenarios || [];
        setScenarios(items);
        const defaultScenario =
          items.find((item) => item.is_default) ||
          items.find((item) => item.scenario === preferredScenario) ||
          items[0];
        if (defaultScenario) setSelectedScenario(defaultScenario.scenario);
      })
      .catch((error) => setAlert({ type: "error", message: `시나리오 목록 조회 실패: ${error.message}` }));
    refreshAutoSubmits();
    const autoSubmitInterval = window.setInterval(refreshAutoSubmits, 30000);
    return () => {
      if (pollingRef.current) window.clearInterval(pollingRef.current);
      window.clearInterval(autoSubmitInterval);
    };
  }, [refreshAutoSubmits]);

  useEffect(() => {
    if (selectedScenario && predictDate) {
      refreshPredictions();
    }
  }, [predictDate, refreshPredictions, selectedScenario]);

  async function handleCollect() {
    try {
      setAlert(null);
      const payload =
        collectionForm.collectType === "full"
          ? {
              collect_type: "full",
              collect_start_date: collectionForm.collectStartDate,
              collect_end_date: collectionForm.collectEndDate,
            }
          : {
              collect_type: "recent",
              recent_target_date: collectionForm.recentTargetDate,
              lookback_days: collectionForm.lookbackDays,
            };
      const job = await startCollect(payload);
      setActiveJobId(job.job_id);
      setJobs((prev) => [{ id: job.job_id, kind: "collect", status: job.status, logs: [], command: job.command }, ...prev]);
      pollJob(job.job_id);
    } catch (error) {
      setAlert({ type: "error", message: error.message });
    }
  }

  async function handlePredict() {
    try {
      setAlert(null);
      const job = await startPredict({
        predict_target_date: predictDate,
        scenario: selectedScenario,
        ensemble_average: true,
        history_lookback_days: predictLookbackDays,
      });
      setActiveJobId(job.job_id);
      setJobs((prev) => [{ id: job.job_id, kind: "predict", status: job.status, logs: [], command: job.command }, ...prev]);
      pollJob(job.job_id);
    } catch (error) {
      setAlert({ type: "error", message: error.message });
    }
  }

  async function handleSubmit() {
    const ok = window.confirm(
      `${predictDate} 경기 예측값을 Statiz 제출 API로 전송할까요?\n이미 제출 마감 시간이 지난 경기는 자동으로 제외됩니다.`,
    );
    if (!ok) return;

    try {
      setAlert(null);
      const job = await startSubmit({
        predict_target_date: predictDate,
        scenario: selectedScenario,
        allow_equal_50: false,
        skip_closed: true,
        cutoff_minutes: 15,
      });
      setActiveJobId(job.job_id);
      setJobs((prev) => [{ id: job.job_id, kind: "submit", status: job.status, logs: [], command: job.command }, ...prev]);
      pollJob(job.job_id);
    } catch (error) {
      setAlert({ type: "error", message: error.message });
    }
  }

  async function handleScheduleAutoSubmit() {
    const ok = window.confirm(
      `${predictDate} 경기 예측값을 경기 시작 20분 전에 자동 제출하도록 예약할까요?\n백엔드 서버가 켜져 있어야 예약이 실행됩니다.`,
    );
    if (!ok) return;

    try {
      setAlert(null);
      const result = await scheduleAutoSubmit({
        predict_target_date: predictDate,
        scenario: selectedScenario,
        allow_equal_50: false,
        skip_closed: true,
        cutoff_minutes: 15,
        minutes_before_start: 20,
      });
      await refreshAutoSubmits();
      setAlert({
        type: "success",
        message: `자동 제출 예약 완료: ${new Date(result.auto_submit.run_at).toLocaleString("ko-KR")}`,
      });
    } catch (error) {
      setAlert({ type: "error", message: error.message });
    }
  }

  async function handleCancelAutoSubmit() {
    if (!activeAutoSubmit) return;
    const ok = window.confirm("이 자동 제출 예약을 취소할까요?");
    if (!ok) return;

    try {
      setAlert(null);
      await cancelAutoSubmit(activeAutoSubmit.id);
      await refreshAutoSubmits();
      setAlert({ type: "success", message: "자동 제출 예약을 취소했습니다." });
    } catch (error) {
      setAlert({ type: "error", message: error.message });
    }
  }

  return (
    <main>
      <header className="app-header">
        <div>
          <p className="eyebrow">Statiz API 기반 KBO 승부예측</p>
          <h1>예측 실행 대시보드</h1>
        </div>
        <div className={health?.ok ? "health ok" : "health"}>
          <span />
          {health?.ok ? "Backend 연결됨" : "Backend 확인 중"}
        </div>
      </header>

      <Alert type={alert?.type} message={alert?.message} onClose={() => setAlert(null)} />

      <section className="layout-grid">
        <DataCollectionPanel
          form={collectionForm}
          setForm={setCollectionForm}
          onCollect={handleCollect}
          running={running && activeJob?.kind === "collect"}
        />
        <PredictionPanel
          predictDate={predictDate}
          setPredictDate={setPredictDate}
          predictLookbackDays={predictLookbackDays}
          setPredictLookbackDays={setPredictLookbackDays}
          scenarios={scenarios}
          selectedScenario={selectedScenario}
          setSelectedScenario={setSelectedScenario}
          onPredict={handlePredict}
          onSubmit={handleSubmit}
          onScheduleAutoSubmit={handleScheduleAutoSubmit}
          onCancelAutoSubmit={handleCancelAutoSubmit}
          onReload={refreshPredictions}
          running={running && activeJob?.kind === "predict"}
          submitting={running && activeJob?.kind === "submit"}
          submissionExists={predictions.submission_exists}
          submissionStatus={predictions.submission_status}
          autoSubmitTask={activeAutoSubmit}
        />
      </section>

      <SummaryCards summary={predictions.summary} submissionStatus={predictions.submission_status} />
      <PredictionTable rows={predictions.rows || []} />
      <LogPanel jobs={jobs} activeJobId={activeJobId} />
    </main>
  );
}
