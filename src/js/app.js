/**
 * Main UI controller for SCP Anons PA System V6 and Piper ONNX Studio.
 * Enable debug logs via `?debug=true` in the URL or
 * `localStorage.setItem("scp_anons_debug", "true")`.
 */
(function initAnonsApp(globalScope) {
  "use strict";

  const { APP_CONFIG, ANNOUNCEMENT_TEXTS } = globalScope.SCP_ANONS_DATA;

  /**
   * Check whether verbose debug logging is enabled.
   * @returns {boolean}
   */
  function isDebugEnabled() {
    try {
      const params = new URLSearchParams(globalScope.location.search);
      if (params.get("debug") === "true") {
        return true;
      }
      return globalScope.localStorage.getItem(APP_CONFIG.debugStorageKey) === "true";
    } catch (_error) {
      return false;
    }
  }

  /**
   * Emit a structured debug log when debug mode is active.
   * @param {string} message
   * @param {Record<string, unknown>} [details]
   */
  function logDebug(message, details) {
    if (!isDebugEnabled()) {
      return;
    }
    if (details) {
      console.debug(`[SCP-Anons] ${message}`, details);
      return;
    }
    console.debug(`[SCP-Anons] ${message}`);
  }

  /**
   * Look up a required DOM element by ID.
   * @param {string} elementId
   * @returns {HTMLElement}
   */
  function getRequiredElement(elementId) {
    const element = document.getElementById(elementId);
    if (!element) {
      throw new Error(`Required DOM element not found: #${elementId}`);
    }
    return element;
  }

  /**
   * Build the canonical audio track key from user selections.
   * @param {string} lang
   * @param {string} eventName
   * @param {string} profile
   * @returns {string}
   */
  function buildAudioKey(lang, eventName, profile) {
    return `${lang}_${eventName}_${profile}`;
  }

  /**
   * Build the relative URL for a WAV audio file.
   * @param {string} audioKey
   * @returns {string}
   */
  function buildAudioPath(audioKey) {
    return `${APP_CONFIG.audioBasePath}/${audioKey}.wav`;
  }

  /**
   * Build the suggested filename for WAV downloads.
   * @param {string} audioKey
   * @returns {string}
   */
  function buildDownloadName(audioKey) {
    return `${APP_CONFIG.downloadPrefix}${audioKey}.wav`;
  }

  /**
   * Retrieve the transcript text for a language and event pair.
   * @param {string} lang
   * @param {string} eventName
   * @returns {string}
   */
  function getTranscriptText(lang, eventName) {
    const langTexts = ANNOUNCEMENT_TEXTS[lang];
    if (!langTexts || !langTexts[eventName]) {
      return "";
    }
    return langTexts[eventName];
  }

  /**
   * Display or clear a status error message in the UI.
   * @param {HTMLElement} statusEl
   * @param {string} message
   */
  function setStatusMessage(statusEl, message) {
    statusEl.textContent = message;
    statusEl.hidden = message.length === 0;
  }

  /**
   * Update an audio element source and optionally start playback.
   * @param {HTMLAudioElement} audioEl
   * @param {string} audioPath
   * @param {boolean} shouldPlay
   * @param {HTMLElement} statusEl
   */
  function updateAudioSource(audioEl, audioPath, shouldPlay, statusEl) {
    audioEl.pause();
    audioEl.src = audioPath;
    setStatusMessage(statusEl, "");

    if (!shouldPlay) {
      return;
    }

    const playPromise = audioEl.play();
    if (playPromise && typeof playPromise.catch === "function") {
      playPromise.catch((error) => {
        logDebug("Audio playback was blocked or failed", {
          audioPath,
          error: String(error),
        });
      });
    }
  }

  /**
   * Update a WAV download link's attributes.
   * @param {HTMLAnchorElement} linkEl
   * @param {string} audioPath
   * @param {string} filename
   */
  function updateDownloadLink(linkEl, audioPath, filename) {
    linkEl.href = audioPath;
    linkEl.download = filename;
    linkEl.hidden = false;
  }

  /**
   * Update the displayed announcement transcript.
   * @param {HTMLElement} msgEl
   * @param {string} text
   */
  function updateTranscript(msgEl, text) {
    msgEl.textContent = text;
  }

  /**
   * Toggle between the dry reference profile and the last selected effect profile.
   * @param {HTMLSelectElement} profileEl
   * @param {{ lastEffectProfile: string }} state
   */
  function toggleCompareProfile(profileEl, state) {
    if (profileEl.value === APP_CONFIG.dryProfile) {
      profileEl.value = state.lastEffectProfile;
      return;
    }
    profileEl.value = APP_CONFIG.dryProfile;
  }

  /**
   * Synchronize preset audio playback, download link, and transcript.
   * @param {Record<string, HTMLElement>} elements
   * @param {{ lastEffectProfile: string }} state
   * @param {boolean} shouldPlay
   */
  function syncPresetView(elements, state, shouldPlay) {
    const lang = elements.lang.value;
    const eventName = elements.event.value;
    const profile = elements.profile.value;
    const audioKey = buildAudioKey(lang, eventName, profile);
    const audioPath = buildAudioPath(audioKey);

    if (profile !== APP_CONFIG.dryProfile) {
      state.lastEffectProfile = profile;
    }

    updateAudioSource(elements.audio, audioPath, shouldPlay, elements.status);
    updateDownloadLink(elements.save, audioPath, buildDownloadName(audioKey));
    updateTranscript(elements.msg, getTranscriptText(lang, eventName));
    logDebug("Preset view synchronized", { audioKey, audioPath, shouldPlay });
  }

  /**
   * Populate the model dropdown from cached server metadata for active engine.
   * @param {Record<string, HTMLElement>} studio
   * @param {{ piperModels: Array, kokoroVoices: Array }} state
   */
  function renderModelOptions(studio, state) {
    const engine = studio.engine.value;
    const isKokoro = engine === "kokoro";
    studio.uploadForm.hidden = isKokoro;
    studio.kokoroUploadForm.hidden = !isKokoro;

    const items = isKokoro ? state.kokoroVoices : state.piperModels;
    studio.model.innerHTML = "";
    if (items.length === 0) {
      const emptyOpt = document.createElement("option");
      emptyOpt.value = "";
      emptyOpt.textContent = isKokoro
        ? "Yüklü Kokoro .pt sesi yok — yukarıdan yükleyin"
        : "Yüklü Piper .onnx modeli yok — yukarıdan yükleyin";
      studio.model.appendChild(emptyOpt);
      return;
    }

    for (const item of items) {
      const option = document.createElement("option");
      option.value = item.id;
      const tag = isKokoro ? `lang:${item.lang_code}` : item.language;
      option.textContent = `${item.name} (${tag})`;
      studio.model.appendChild(option);
    }
  }

  /**
   * Fetch installed Piper and Kokoro voices from the local API.
   * @param {Record<string, HTMLElement>} studio
   * @param {{ piperModels: Array, kokoroVoices: Array }} state
   */
  async function refreshModels(studio, state) {
    const response = await fetch(`${APP_CONFIG.apiBase}/models`);
    if (!response.ok) {
      throw new Error(`Model listesi alınamadı (HTTP ${response.status})`);
    }
    const payload = await response.json();
    state.piperModels = payload.models || [];
    state.kokoroVoices = payload.kokoro_voices || [];
    renderModelOptions(studio, state);
    setStatusMessage(studio.status, "");
  }

  /**
   * Upload a new Piper .onnx/.pt/.ckpt and config pair to the local server.
   * @param {Record<string, HTMLElement>} studio
   * @param {{ piperModels: Array, kokoroVoices: Array }} state
   */
  async function handleModelUpload(studio, state) {
    const onnxInput = studio.onnxFile;
    const configInput = studio.configFile;
    if (!onnxInput.files[0] || !configInput.files[0]) {
      setStatusMessage(
        studio.status,
        "Lütfen hem model (.onnx/.pt/.ckpt) hem yapılandırma (.json) seçin."
      );
      return;
    }

    const selectedName = onnxInput.files[0].name.toLowerCase();
    const needsConvert = selectedName.endsWith(".pt") || selectedName.endsWith(".ckpt");
    const formData = new FormData();
    formData.append("onnx_file", onnxInput.files[0]);
    formData.append("config_file", configInput.files[0]);

    studio.uploadBtn.disabled = true;
    setStatusMessage(
      studio.status,
      needsConvert ? "Checkpoint .onnx formatına dönüştürülüyor..." : ""
    );
    try {
      const response = await fetch(`${APP_CONFIG.apiBase}/models/upload`, {
        method: "POST",
        body: formData,
      });
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.detail || "Model yüklenemedi.");
      }
      await refreshModels(studio, state);
      if (payload.model && payload.model.id) {
        studio.model.value = payload.model.id;
      }
      studio.uploadForm.reset();
      logDebug("Uploaded Piper model", payload);
    } catch (error) {
      setStatusMessage(studio.status, String(error.message || error));
    } finally {
      studio.uploadBtn.disabled = false;
    }
  }

  /**
   * Upload a Kokoro-82M .pt voice embedding to the local server.
   * @param {Record<string, HTMLElement>} studio
   * @param {{ piperModels: Array, kokoroVoices: Array }} state
   */
  async function handleKokoroUpload(studio, state) {
    const ptInput = studio.kokoroFile;
    if (!ptInput.files[0]) {
      setStatusMessage(studio.status, "Lütfen bir Kokoro .pt ses dosyası seçin.");
      return;
    }

    const formData = new FormData();
    formData.append("pt_file", ptInput.files[0]);

    studio.kokoroUploadBtn.disabled = true;
    setStatusMessage(studio.status, "");
    try {
      const response = await fetch(`${APP_CONFIG.apiBase}/kokoro/upload`, {
        method: "POST",
        body: formData,
      });
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.detail || "Kokoro sesi yüklenemedi.");
      }
      await refreshModels(studio, state);
      if (payload.voice && payload.voice.id) {
        studio.model.value = payload.voice.id;
      }
      studio.kokoroUploadForm.reset();
      logDebug("Uploaded Kokoro voice", payload);
    } catch (error) {
      setStatusMessage(studio.status, String(error.message || error));
    } finally {
      studio.kokoroUploadBtn.disabled = false;
    }
  }

  /**
   * Request live TTS synthesis with PA DSP effects from the local server.
   * @param {Record<string, HTMLElement>} studio
   * @param {{ studioUrl: string | null }} state
   */
  async function handleSynthesize(studio, state) {
    const engine = studio.engine.value;
    const modelId = studio.model.value;
    const text = studio.text.value.trim();
    const profile = studio.profile.value;
    const includeChime = studio.chime.checked;

    if (!modelId) {
      setStatusMessage(studio.status, "Önce bir ses modeli yükleyin.");
      return;
    }
    if (!text) {
      setStatusMessage(studio.status, "Lütfen anons metnini yazın.");
      return;
    }

    studio.generateBtn.disabled = true;
    setStatusMessage(studio.status, "");
    try {
      const response = await fetch(`${APP_CONFIG.apiBase}/synthesize`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          engine,
          model_id: modelId,
          text,
          profile,
          include_chime: includeChime,
        }),
      });
      if (!response.ok) {
        const errPayload = await response.json().catch(() => ({}));
        throw new Error(errPayload.detail || `Sentez hatası (HTTP ${response.status})`);
      }

      const wavBlob = await response.blob();
      if (state.studioUrl) {
        URL.revokeObjectURL(state.studioUrl);
      }
      state.studioUrl = URL.createObjectURL(wavBlob);
      const filename = `V6_${engine}_${modelId}_${profile}.wav`;
      updateAudioSource(studio.audio, state.studioUrl, true, studio.status);
      updateDownloadLink(studio.save, state.studioUrl, filename);
      logDebug("Synthesized announcement", { engine, modelId, profile, includeChime });
    } catch (error) {
      setStatusMessage(studio.status, String(error.message || error));
    } finally {
      studio.generateBtn.disabled = false;
    }
  }

  /**
   * Probe the local Python API and enable or disable the Studio panel.
   * @param {Record<string, HTMLElement>} studio
   * @param {{ piperModels: Array, kokoroVoices: Array }} state
   */
  async function connectStudioBackend(studio, state) {
    if (globalScope.location.protocol === "file:") {
      studio.hint.textContent =
        "Canlı stüdyo için yerel sunucuyu başlatın: uv run scp-anons";
      studio.uploadBtn.disabled = true;
      studio.kokoroUploadBtn.disabled = true;
      studio.generateBtn.disabled = true;
      return;
    }

    try {
      const response = await fetch(`${APP_CONFIG.apiBase}/health`);
      if (!response.ok) {
        throw new Error("API offline");
      }
      const health = await response.json();
      const kokoroNote = health.kokoro_available
        ? "Kokoro-82M hazır."
        : "Kokoro-82M için: uv sync";
      studio.hint.textContent = `Yerel TTS sunucusu aktif · Piper hazır · ${kokoroNote}`;
      studio.hint.classList.add("online");
      await refreshModels(studio, state);
    } catch (_error) {
      studio.hint.textContent =
        "Yerel sunucuya ulaşılamadı. Başlatmak için: uv run scp-anons";
      studio.uploadBtn.disabled = true;
      studio.kokoroUploadBtn.disabled = true;
      studio.generateBtn.disabled = true;
    }
  }

  /**
   * Wire up preset player and TTS studio controls.
   */
  function initApp() {
    const presetElements = {
      lang: getRequiredElement("lang"),
      event: getRequiredElement("event"),
      profile: getRequiredElement("profile"),
      msg: getRequiredElement("msg"),
      status: getRequiredElement("status"),
      audio: getRequiredElement("audio"),
      compare: getRequiredElement("compare"),
      save: getRequiredElement("save"),
    };

    const studioElements = {
      hint: getRequiredElement("studio-hint"),
      engine: getRequiredElement("studio-engine"),
      uploadForm: getRequiredElement("upload-form"),
      onnxFile: getRequiredElement("onnx-file"),
      configFile: getRequiredElement("config-file"),
      uploadBtn: getRequiredElement("upload-btn"),
      kokoroUploadForm: getRequiredElement("kokoro-upload-form"),
      kokoroFile: getRequiredElement("kokoro-file"),
      kokoroUploadBtn: getRequiredElement("kokoro-upload-btn"),
      model: getRequiredElement("studio-model"),
      profile: getRequiredElement("studio-profile"),
      text: getRequiredElement("studio-text"),
      chime: getRequiredElement("studio-chime"),
      status: getRequiredElement("studio-status"),
      audio: getRequiredElement("studio-audio"),
      generateBtn: getRequiredElement("studio-generate"),
      save: getRequiredElement("studio-save"),
    };

    const state = {
      lastEffectProfile: APP_CONFIG.defaultEffectProfile,
      studioUrl: null,
      piperModels: [],
      kokoroVoices: [],
    };

    for (const selectEl of [
      presetElements.lang,
      presetElements.event,
      presetElements.profile,
    ]) {
      selectEl.addEventListener("change", () =>
        syncPresetView(presetElements, state, false)
      );
    }

    presetElements.compare.addEventListener("click", () => {
      toggleCompareProfile(presetElements.profile, state);
      syncPresetView(presetElements, state, true);
    });

    presetElements.audio.addEventListener("error", () => {
      const failedSrc = presetElements.audio.getAttribute("src") || "";
      setStatusMessage(
        presetElements.status,
        `Ses dosyası yüklenemedi: ${failedSrc}`
      );
      logDebug("Audio element reported an error", { failedSrc });
    });

    studioElements.engine.addEventListener("change", () => {
      renderModelOptions(studioElements, state);
      setStatusMessage(studioElements.status, "");
    });

    studioElements.uploadForm.addEventListener("submit", (event) => {
      event.preventDefault();
      handleModelUpload(studioElements, state);
    });

    studioElements.kokoroUploadForm.addEventListener("submit", (event) => {
      event.preventDefault();
      handleKokoroUpload(studioElements, state);
    });

    studioElements.generateBtn.addEventListener("click", () => {
      handleSynthesize(studioElements, state);
    });

    syncPresetView(presetElements, state, false);
    connectStudioBackend(studioElements, state);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initApp);
  } else {
    initApp();
  }
})(window);
