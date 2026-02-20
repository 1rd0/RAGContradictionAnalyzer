const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

function toUrl(path) {
  return `${API_BASE}${path}`;
}

async function parseResponse(response) {
  const text = await response.text();
  let data = null;

  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { raw: text };
  }

  if (!response.ok) {
    const message =
      (data && (data.detail || data.message || data.error)) ||
      `HTTP ${response.status}`;
    throw new Error(message);
  }

  return data;
}

export async function fetchHealth() {
  const response = await fetch(toUrl("/health"), {
    method: "GET"
  });
  return parseResponse(response);
}

export async function ingestDocument(payload) {
  const formData = new FormData();
  formData.append("file", payload.file);
  formData.append("source_id", payload.sourceId);
  formData.append("source_title", payload.sourceTitle);
  formData.append("source_url", payload.sourceUrl || "");
  formData.append("source_author", payload.sourceAuthor || "");
  formData.append("source_date", payload.sourceDate || "");
  formData.append("source_doc_type", payload.sourceDocType || "");
  formData.append("source_authority", payload.sourceAuthority || "");
  formData.append("authority_method", payload.authorityMethod || "");
  formData.append("mode", payload.mode || "dedup");

  const response = await fetch(toUrl("/ingest"), {
    method: "POST",
    body: formData
  });

  return parseResponse(response);
}

export async function runQuery(payload) {
  const response = await fetch(toUrl("/query"), {
    method: "POST",
    headers: {
      "Content-Type": "application/json"
    },
    body: JSON.stringify({
      question: payload.question,
      top_k: payload.topK,
      language: payload.language || "auto",
      mode: payload.mode || "full"
    })
  });

  return parseResponse(response);
}

export async function fetchResolverSettings() {
  const response = await fetch(toUrl("/resolver/settings"), {
    method: "GET"
  });
  return parseResponse(response);
}

export async function saveResolverSettings(payload) {
  const response = await fetch(toUrl("/resolver/settings"), {
    method: "POST",
    headers: {
      "Content-Type": "application/json"
    },
    body: JSON.stringify({
      w_year: payload.wYear,
      w_doc_type: payload.wDocType,
      w_authority: payload.wAuthority,
      delta: payload.delta
    })
  });
  return parseResponse(response);
}

export async function runResolverTune(payload) {
  const formData = new FormData();
  if (payload.datasetFile) {
    formData.append("dataset_file", payload.datasetFile);
  }
  if (payload.datasetJson) {
    formData.append("dataset_json", payload.datasetJson);
  }
  formData.append("seed", String(payload.seed ?? 42));
  formData.append("dev_ratio", String(payload.devRatio ?? 0.3));
  formData.append("step", String(payload.step ?? 0.05));
  formData.append("delta_min", String(payload.deltaMin ?? 0.0));
  formData.append("delta_max", String(payload.deltaMax ?? 0.3));
  formData.append("delta_step", String(payload.deltaStep ?? 0.05));

  const response = await fetch(toUrl("/resolver/tune"), {
    method: "POST",
    body: formData
  });
  return parseResponse(response);
}
