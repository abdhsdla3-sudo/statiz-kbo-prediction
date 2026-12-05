export default function LogPanel({ jobs, activeJobId }) {
  const activeJob = jobs.find((job) => job.id === activeJobId) || jobs[0];
  const logs = activeJob?.logs || [];

  return (
    <section className="panel log-panel">
      <div className="panel-heading">
        <div>
          <h2>실행 로그</h2>
          <p>stdout / stderr 출력이 이곳에 표시됩니다.</p>
        </div>
        {activeJob ? <span className={`status-pill ${activeJob.status}`}>{activeJob.status}</span> : null}
      </div>

      <div className="log-meta">
        {activeJob ? (
          <>
            <span>작업: {activeJob.kind}</span>
            <span>Job ID: {activeJob.id.slice(0, 8)}</span>
          </>
        ) : (
          <span>아직 실행된 작업이 없습니다.</span>
        )}
      </div>
      <pre className="log-output">
        {logs.length ? logs.join("\n") : "버튼을 클릭하면 실행 로그가 표시됩니다."}
      </pre>
    </section>
  );
}
