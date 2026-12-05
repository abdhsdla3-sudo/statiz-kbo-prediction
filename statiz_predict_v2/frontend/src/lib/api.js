const API_BASE = "";

async function request(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
    ...options,
  });

  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = await response.json();
      detail = body.detail || detail;
    } catch {
      // Keep the status text when the backend did not return JSON.
    }
    throw new Error(detail);
  }

  return response.json();
}

export function getHealth() {
  return request("/api/health");
}

export function getScenarios() {
  return request("/api/scenarios");
}

export function startCollect(payload) {
  return request("/api/collect", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function startPredict(payload) {
  return request("/api/predict", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function startSubmit(payload) {
  return request("/api/submit", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function scheduleAutoSubmit(payload) {
  return request("/api/auto-submit", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function getAutoSubmits() {
  return request("/api/auto-submit");
}

export function cancelAutoSubmit(taskId) {
  return request(`/api/auto-submit/${taskId}`, {
    method: "DELETE",
  });
}

export function getJob(jobId) {
  return request(`/api/jobs/${jobId}`);
}

export function getPredictions(date, scenario) {
  const params = new URLSearchParams({ date });
  if (scenario) params.set("scenario", scenario);
  return request(`/api/predictions?${params.toString()}`);
}

export function submissionDownloadUrl(date, scenario) {
  const params = new URLSearchParams({ date });
  if (scenario) params.set("scenario", scenario);
  return `/api/submission-file?${params.toString()}`;
}
