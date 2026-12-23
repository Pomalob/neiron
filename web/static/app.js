const { createApp } = Vue;

async function api(url, options = {}) {
  const res = await fetch(url, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
  return data;
}

createApp({
  data() {
    return {
      tab: "pressure",
      tabs: [
        { id: "pressure", label: "Прогноз давления" },
        { id: "nomenclature", label: "Поиск номенклатур" },
        { id: "ocr", label: "Считывание маркировки" },
      ],
      pressure: {
        stations: [],
        dates: [],
        station: "",
        date: "",
        directory: "",
        loadedDirectory: "",
        rows: [],
        history: [],
        loading: false,
        error: "",
        download: "",
      },
      nom: {
        query: "",
        file: null,
        loadingText: false,
        rows: [],
        loading: false,
        error: "",
        download: "",
        downloadXlsx: "",
        job: "",
        seconds: null,
        edits: {},
        saved: {},
      },
      ocr: {
        photo: null,
        directory: "",
        engine: "paddleocr_mobile",
        flip: false,
        limit: null,
        running: false,
        done: 0,
        total: 0,
        current: "",
        percent: 0,
        error: "",
        rows: [],
        review: [],
        summary: null,
        download: "",
      },
    };
  },
  computed: {
    pressureValues() {
      const vals = [];
      for (const r of this.pressure.rows) {
        for (const k of ["P_in", "P_out", "P_in_fact"]) {
          if (r[k] !== null && r[k] !== undefined) vals.push(Number(r[k]));
        }
      }
      return vals.length ? vals : [0, 1];
    },
    pressureScale() {
      const min = Math.min(...this.pressureValues);
      const max = Math.max(...this.pressureValues);
      const pad = Math.max(0.4, (max - min) * 0.12);
      return { min: min - pad, max: max + pad };
    },
    pressureGrid() {
      const { min, max } = this.pressureScale;
      return [0, 1, 2, 3, 4].map((i) => {
        const v = max - ((max - min) * i) / 4;
        return { y: 24 + (i * 250) / 4, label: v.toFixed(1) };
      });
    },
    pressurePathIn() { return this.makePath("P_in"); },
    pressurePathOut() { return this.makePath("P_out"); },
    pressurePathInFact() { return this.makePath("P_in_fact"); },
    historyPathIn() { return this.makeHistoryPath("P_in"); },
    historyPathOut() { return this.makeHistoryPath("P_out"); },
  },
  methods: {
    makeHistoryPath(key) {
      const rows = this.pressure.history || [];
      const vals = rows.map((r) => Number(r[key])).filter((v) => Number.isFinite(v));
      if (vals.length < 2) return "";
      const min = Math.min(...vals), max = Math.max(...vals);
      const pad = Math.max(0.4, (max - min) * 0.12);
      const span = max - min + 2 * pad || 1;
      return rows
        .map((r, i) => {
          const v = Number(r[key]);
          if (!Number.isFinite(v)) return null;
          const x = 20 + (i * 720) / Math.max(rows.length - 1, 1);
          const y = 20 + (1 - (v - min + pad) / span) * 160;
          return `${x.toFixed(1)},${y.toFixed(1)}`;
        })
        .filter(Boolean)
        .join(" ");
    },
    makePath(key) {
      const rows = this.pressure.rows;
      if (!rows.length) return "";
      const { min, max } = this.pressureScale;
      const n = rows.length;
      const x = (i) => 48 + (i * 700) / Math.max(n - 1, 1);
      const y = (v) => 24 + (1 - (v - min) / (max - min)) * 250;
      const pts = [];
      rows.forEach((r, i) => {
        const v = r[key];
        if (v !== null && v !== undefined) pts.push(`${x(i).toFixed(1)},${y(Number(v)).toFixed(1)}`);
      });
      return pts.join(" ");
    },
    async loadStations() {
      this._stationsPromise = (async () => {
        try {
          const q = this.pressure.directory ? `?directory=${encodeURIComponent(this.pressure.directory)}` : "";
          const data = await api("/api/pressure/stations" + q);
          this.pressure.stations = data.stations;
          this.pressure.loadedDirectory = this.pressure.directory;
          if (data.stations.length) {
            this.pressure.station = data.stations[0];
            await this.loadDates();
          }
        } catch (e) {
          this.pressure.error = e.message;
        }
      })();
      return this._stationsPromise;
    },
    async loadDates() {
      this.pressure.error = "";
      try {
        const q = this.pressure.directory ? `&directory=${encodeURIComponent(this.pressure.directory)}` : "";
        const data = await api(`/api/pressure/dates?station=${encodeURIComponent(this.pressure.station)}` + q);
        this.pressure.dates = data.dates;
        this.pressure.date = data.dates[data.dates.length - 1] || "";
      } catch (e) {
        this.pressure.error = e.message;
      }
    },
    async runPressure() {
      if (this._stationsPromise) await this._stationsPromise;
      if (this.pressure.loadedDirectory !== this.pressure.directory) {
        await this.loadStations();
      }
      if (!this.pressure.dates.includes(this.pressure.date)) {
        this.pressure.date = this.pressure.dates[this.pressure.dates.length - 1] || "";
      }
      if (!this.pressure.date) {
        this.pressure.error = "нет доступных дат для этой директории";
        return;
      }
      this.pressure.loading = true;
      this.pressure.error = "";
      try {
        const data = await api("/api/pressure/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            station: this.pressure.station,
            date: this.pressure.date,
            directory: this.pressure.directory || null,
          }),
        });
        this.pressure.rows = data.rows;
        this.pressure.history = data.history || [];
        const q = this.pressure.directory ? `?directory=${encodeURIComponent(this.pressure.directory)}` : "";
        this.pressure.download = data.download + q;
      } catch (e) {
        this.pressure.error = e.message;
        this.pressure.rows = [];
        this.pressure.history = [];
        this.pressure.download = "";
      } finally {
        this.pressure.loading = false;
      }
    },
    pickFile(event) {
      this.nom.file = event.target.files[0] || null;
      this.nom.rows = [];
      this.nom.download = "";
      this.nom.downloadXlsx = "";
      this.nom.job = "";
      this.nom.seconds = null;
      this.nom.edits = {};
      this.nom.saved = {};
      this.nom.error = "";
    },
    async runNomenclature() {
      if (!this.nom.file) return;
      this.nom.loading = true;
      this.nom.error = "";
      try {
        const fd = new FormData();
        fd.append("file", this.nom.file);
        const data = await api("/api/nomenclature/match", { method: "POST", body: fd });
        this.nom.rows = data.rows;
        this.nom.download = data.download;
        this.nom.downloadXlsx = data.download_xlsx;
        this.nom.job = data.job;
        this.nom.seconds = data.seconds;
        this.nom.edits = {};
        this.nom.saved = {};
        data.rows.forEach((r, i) => {
          this.nom.edits[i] = r.top1 || "";
        });
      } catch (e) {
        this.nom.error = e.message;
      } finally {
        this.nom.loading = false;
      }
    },
    async runNomenclatureText() {
      if (!this.nom.query.trim()) return;
      this.nom.loadingText = true;
      this.nom.error = "";
      try {
        const fd = new FormData();
        fd.append("query", this.nom.query.trim());
        const data = await api("/api/nomenclature/match", { method: "POST", body: fd });
        this.nom.rows = data.rows;
        this.nom.download = data.download;
        this.nom.downloadXlsx = data.download_xlsx;
        this.nom.job = data.job;
        this.nom.seconds = data.seconds;
        this.nom.edits = {};
        this.nom.saved = {};
        data.rows.forEach((r, i) => { this.nom.edits[i] = r.top1 || ""; });
      } catch (e) {
        this.nom.error = e.message;
      } finally {
        this.nom.loadingText = false;
      }
    },
    nomCandidates(row) {
      return [row.top1, row.top2, row.top3, row.top4, row.top5].filter((x) => x);
    },
    async saveCorrection(row, i) {
      try {
        const data = await api("/api/nomenclature/correct", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            job: this.nom.job,
            query: row.query,
            sheet: row.sheet,
            chosen: this.nom.edits[i],
            original_top1: row.top1,
            candidates: this.nomCandidates(row),
          }),
        });
        this.nom.saved[i] = data.saved;
      } catch (e) {
        this.nom.error = e.message;
      }
    },
    pickOcrPhoto(event) {
      this.ocr.photo = event.target.files[0] || null;
      this.ocr.rows = [];
      this.ocr.review = [];
      this.ocr.summary = null;
      this.ocr.error = "";
    },
    async uploadOcrPhoto() {
      if (!this.ocr.photo) return;
      this.ocr.running = true;
      this.ocr.error = "";
      this.ocr.rows = [];
      this.ocr.review = [];
      this.ocr.summary = null;
      this.ocr.download = "";
      try {
        const fd = new FormData();
        fd.append("file", this.ocr.photo);
        fd.append("engine", this.ocr.engine);
        fd.append("flip", String(this.ocr.flip));
        const { job } = await api("/api/ocr/upload", { method: "POST", body: fd });
        await this.pollOcr(job);
      } catch (e) {
        this.ocr.error = e.message;
        this.ocr.running = false;
      }
    },
    async runOcr() {
      this.ocr.running = true;
      this.ocr.error = "";
      this.ocr.rows = [];
      this.ocr.review = [];
      this.ocr.summary = null;
      this.ocr.download = "";
      this.ocr.done = 0;
      this.ocr.total = 0;
      this.ocr.percent = 0;
      try {
        const body = {
          directory: this.ocr.directory,
          engine: this.ocr.engine,
          flip: this.ocr.flip,
          limit: this.ocr.limit || null,
        };
        const { job } = await api("/api/ocr/run", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
        await this.pollOcr(job);
      } catch (e) {
        this.ocr.error = e.message;
        this.ocr.running = false;
      }
    },
    async pollOcr(job) {
      const tick = async () => {
        try {
          const st = await api(`/api/ocr/status/${job}`);
          this.ocr.done = st.done;
          this.ocr.total = st.total;
          this.ocr.current = st.current || "";
          this.ocr.percent = st.total ? Math.round((st.done / st.total) * 100) : 0;
          if (st.state === "error") {
            this.ocr.error = st.error || "ошибка обработки";
            this.ocr.running = false;
            return;
          }
          if (st.state === "done") {
            const data = await api(`/api/ocr/result/${job}`);
            this.ocr.rows = data.rows;
            this.ocr.review = data.review;
            this.ocr.summary = data.summary;
            this.ocr.download = data.download;
            this.ocr.running = false;
            return;
          }
          setTimeout(tick, 1000);
        } catch (e) {
          this.ocr.error = e.message;
          this.ocr.running = false;
        }
      };
      setTimeout(tick, 800);
    },
  },
  mounted() {
    this.loadStations();
  },
}).mount("#app");
