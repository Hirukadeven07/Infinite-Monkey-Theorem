//! SQLite persistence for runs, samples, per-question results and completed bench items.
//! The schema is the Python app's, so existing databases keep working.

use std::collections::HashSet;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{params, Connection, OptionalExtension, Row};
use serde::Serialize;
use serde_json::Value;

use crate::metrics::ResultRow;
use crate::schema::SampleRecord;

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created REAL, kind TEXT, status TEXT,
    config_json TEXT, lock_json TEXT);
CREATE TABLE IF NOT EXISTS samples (
    run_id INTEGER, question_id TEXT, method TEXT, budget INTEGER, idx INTEGER, text TEXT,
    answer TEXT, correct INTEGER, prm_json TEXT, tokens INTEGER, seconds REAL);
CREATE INDEX IF NOT EXISTS samples_run ON samples(run_id, question_id);
CREATE TABLE IF NOT EXISTS results (
    run_id INTEGER, question_id TEXT, method TEXT, budget INTEGER, accuracy REAL,
    tokens INTEGER, seconds REAL, PRIMARY KEY (run_id, question_id, method, budget));
CREATE TABLE IF NOT EXISTS items_done (
    run_id INTEGER, question_id TEXT, item TEXT, budget INTEGER, gpu TEXT, detail_json TEXT,
    PRIMARY KEY (run_id, question_id, item, budget));
";

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Run {
    pub id: i64,
    pub created: f64,
    pub kind: String,
    pub status: String,
    pub config: Value,
    pub lock: Value,
}

pub type StoreResult<T> = rusqlite::Result<T>;

pub struct Store {
    db: Mutex<Connection>,
}

fn json(text: Option<String>) -> Value {
    text.and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(Value::Null)
}

fn run_from(row: &Row) -> StoreResult<Run> {
    Ok(Run {
        id: row.get("id")?,
        created: row.get("created")?,
        kind: row.get("kind")?,
        status: row.get("status")?,
        config: json(row.get("config_json")?),
        lock: json(row.get("lock_json")?),
    })
}

impl Store {
    pub fn open(path: &Path) -> StoreResult<Store> {
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            let _ = std::fs::create_dir_all(dir);
        }
        let conn = Connection::open(path)?;
        // WAL with NORMAL sync: a commit no longer waits for a full fsync (about 9 ms each on
        // Windows), and a crash can lose at most the last commits, never corrupt the file.
        // Resume redoes any item whose commit was lost.
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.busy_timeout(std::time::Duration::from_secs(5))?;
        Self::init(conn)
    }

    pub fn in_memory() -> StoreResult<Store> {
        Self::init(Connection::open_in_memory()?)
    }

    fn init(conn: Connection) -> StoreResult<Store> {
        conn.execute_batch(SCHEMA)?;
        Ok(Store { db: Mutex::new(conn) })
    }

    /// Run `f` on tokio's blocking thread pool. Use this from async code: a SQLite call (or
    /// waiting for the lock while another one runs) would otherwise hold up every task on the
    /// caller's runtime thread.
    pub async fn call<T, F>(self: &Arc<Self>, f: F) -> StoreResult<T>
    where
        F: FnOnce(&Store) -> StoreResult<T> + Send + 'static,
        T: Send + 'static,
    {
        let me = Arc::clone(self);
        match tokio::task::spawn_blocking(move || f(&me)).await {
            Ok(res) => res,
            Err(e) if e.is_panic() => std::panic::resume_unwind(e.into_panic()),
            // Only when the runtime is shutting down.
            Err(e) => Err(rusqlite::Error::SqliteFailure(
                rusqlite::ffi::Error::new(rusqlite::ffi::SQLITE_INTERRUPT),
                Some(e.to_string()),
            )),
        }
    }

    fn with<T>(&self, f: impl FnOnce(&mut Connection) -> StoreResult<T>) -> StoreResult<T> {
        let mut db = self.db.lock().unwrap_or_else(|e| e.into_inner());
        f(&mut db)
    }

    // -- runs ------------------------------------------------------------------------------

    pub fn create_run(&self, kind: &str, config: &Value, lock: &Value) -> StoreResult<i64> {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0);
        self.with(|db| {
            db.execute(
                "INSERT INTO runs (created, kind, status, config_json, lock_json) VALUES (?,?,?,?,?)",
                params![now, kind, "created", config.to_string(), lock.to_string()],
            )?;
            Ok(db.last_insert_rowid())
        })
    }

    pub fn get_run(&self, run_id: i64) -> StoreResult<Option<Run>> {
        self.with(|db| db.query_row("SELECT * FROM runs WHERE id = ?", [run_id], run_from).optional())
    }

    pub fn list_runs(&self, kind: &str) -> StoreResult<Vec<Run>> {
        self.with(|db| {
            let mut st = db.prepare("SELECT * FROM runs WHERE kind = ? ORDER BY id DESC")?;
            let rows = st.query_map([kind], run_from)?;
            rows.collect()
        })
    }

    pub fn set_status(&self, run_id: i64, status: &str) -> StoreResult<()> {
        self.with(|db| db.execute("UPDATE runs SET status = ? WHERE id = ?", params![status, run_id]).map(drop))
    }

    // -- samples ---------------------------------------------------------------------------

    pub fn add_samples(
        &self,
        run_id: i64,
        qid: &str,
        method: &str,
        budget: i64,
        samples: &[SampleRecord],
    ) -> StoreResult<()> {
        self.with(|db| {
            let tx = db.transaction()?;
            insert_samples(&tx, run_id, qid, method, budget, samples)?;
            tx.commit()
        })
    }

    pub fn samples(&self, run_id: i64, qid: &str) -> StoreResult<Vec<SampleRecord>> {
        self.with(|db| {
            let mut st = db.prepare("SELECT * FROM samples WHERE run_id = ? AND question_id = ? ORDER BY rowid")?;
            let rows = st.query_map(params![run_id, qid], |r| {
                let prm: Option<String> = r.get("prm_json")?;
                Ok(SampleRecord {
                    idx: r.get::<_, i64>("idx")? as usize,
                    text: r.get("text")?,
                    answer: r.get("answer")?,
                    correct: r.get::<_, i64>("correct")? != 0,
                    prm_steps: prm.and_then(|p| serde_json::from_str(&p).ok()),
                    tokens: r.get("tokens")?,
                    seconds: r.get("seconds")?,
                })
            })?;
            rows.collect()
        })
    }

    // -- results ---------------------------------------------------------------------------

    pub fn save_rows(&self, run_id: i64, rows: &[ResultRow]) -> StoreResult<()> {
        self.with(|db| {
            let tx = db.transaction()?;
            insert_rows(&tx, run_id, rows)?;
            tx.commit()
        })
    }

    pub fn rows(&self, run_id: i64) -> StoreResult<Vec<ResultRow>> {
        self.with(|db| {
            let mut st = db.prepare("SELECT * FROM results WHERE run_id = ? ORDER BY rowid")?;
            let rows = st.query_map([run_id], |r| {
                Ok(ResultRow {
                    question_id: r.get("question_id")?,
                    method: r.get("method")?,
                    budget: r.get("budget")?,
                    accuracy: r.get("accuracy")?,
                    tokens: r.get("tokens")?,
                    seconds: r.get("seconds")?,
                })
            })?;
            rows.collect()
        })
    }

    // -- items -----------------------------------------------------------------------------

    pub fn mark_done(
        &self,
        run_id: i64,
        qid: &str,
        item: &str,
        budget: i64,
        gpu: Option<&str>,
        detail: &Value,
    ) -> StoreResult<()> {
        self.with(|db| insert_done(db, run_id, qid, item, budget, gpu, detail))
    }

    /// Save a finished bench item: its samples, result rows and done marker, all or nothing.
    /// Without one transaction a crash between the writes would leave samples behind, and
    /// resume would store them a second time.
    #[allow(clippy::too_many_arguments)]
    pub fn finish_item(
        &self,
        run_id: i64,
        qid: &str,
        item: &str,
        budget: i64,
        samples: &[SampleRecord],
        rows: &[ResultRow],
        gpu: Option<&str>,
        detail: &Value,
    ) -> StoreResult<()> {
        self.with(|db| {
            let tx = db.transaction()?;
            insert_samples(&tx, run_id, qid, item, budget, samples)?;
            insert_rows(&tx, run_id, rows)?;
            insert_done(&tx, run_id, qid, item, budget, gpu, detail)?;
            tx.commit()
        })
    }

    pub fn failed_count(&self, run_id: i64) -> StoreResult<usize> {
        self.with(|db| {
            let mut st = db.prepare("SELECT detail_json FROM items_done WHERE run_id = ?")?;
            let details = st.query_map([run_id], |r| r.get::<_, Option<String>>(0))?;
            let mut n = 0;
            for d in details {
                if json(d?).get("failed").is_some() {
                    n += 1;
                }
            }
            Ok(n)
        })
    }

    pub fn done_items(&self, run_id: i64) -> StoreResult<HashSet<(String, String, i64)>> {
        self.with(|db| {
            let mut st = db.prepare("SELECT question_id, item, budget FROM items_done WHERE run_id = ?")?;
            let rows = st.query_map([run_id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?;
            rows.collect()
        })
    }
}

fn insert_samples(
    db: &Connection,
    run_id: i64,
    qid: &str,
    method: &str,
    budget: i64,
    samples: &[SampleRecord],
) -> StoreResult<()> {
    let mut st = db.prepare_cached("INSERT INTO samples VALUES (?,?,?,?,?,?,?,?,?,?,?)")?;
    for s in samples {
        let prm = serde_json::to_string(&s.prm_steps).unwrap_or_else(|_| "null".into());
        st.execute(params![
            run_id,
            qid,
            method,
            budget,
            s.idx as i64,
            s.text,
            s.answer,
            s.correct as i64,
            prm,
            s.tokens,
            s.seconds
        ])?;
    }
    Ok(())
}

fn insert_rows(db: &Connection, run_id: i64, rows: &[ResultRow]) -> StoreResult<()> {
    let mut st = db.prepare_cached("INSERT OR REPLACE INTO results VALUES (?,?,?,?,?,?,?)")?;
    for r in rows {
        st.execute(params![run_id, r.question_id, r.method, r.budget, r.accuracy, r.tokens, r.seconds])?;
    }
    Ok(())
}

fn insert_done(
    db: &Connection,
    run_id: i64,
    qid: &str,
    item: &str,
    budget: i64,
    gpu: Option<&str>,
    detail: &Value,
) -> StoreResult<()> {
    db.prepare_cached("INSERT OR REPLACE INTO items_done VALUES (?,?,?,?,?,?)")?
        .execute(params![run_id, qid, item, budget, gpu, detail.to_string()])
        .map(drop)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// While another thread holds the database (a long write), waiting for the store must not
    /// freeze the async thread the caller runs on: other tasks there keep going.
    #[tokio::test(flavor = "current_thread")]
    async fn a_busy_database_does_not_block_the_runtime() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::Duration;

        let st = Arc::new(Store::in_memory().unwrap());
        let rid = st.create_run("bench", &json!({}), &json!({})).unwrap();
        let (held_tx, held_rx) = std::sync::mpsc::channel();
        let holder = {
            let st = Arc::clone(&st);
            std::thread::spawn(move || {
                let _db = st.db.lock().unwrap();
                held_tx.send(()).unwrap();
                std::thread::sleep(Duration::from_millis(300));
            })
        };
        held_rx.recv().unwrap();
        let ticks = Arc::new(AtomicUsize::new(0));
        let ticker = {
            let ticks = Arc::clone(&ticks);
            tokio::spawn(async move {
                loop {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                    ticks.fetch_add(1, Ordering::SeqCst);
                }
            })
        };
        let run = st.call(move |s| s.get_run(rid)).await.unwrap();
        assert_eq!(run.unwrap().id, rid);
        ticker.abort();
        holder.join().unwrap();
        let n = ticks.load(Ordering::SeqCst);
        assert!(n >= 5, "other tasks ran {n} times in 300 ms");
    }

    #[test]
    fn roundtrip() {
        let st = Store::in_memory().unwrap();
        let rid = st.create_run("bench", &json!({"a": 1}), &json!({"m": "x"})).unwrap();
        let run = st.get_run(rid).unwrap().unwrap();
        assert_eq!(
            (run.status.as_str(), run.config.clone(), run.lock),
            ("created", json!({"a": 1}), json!({"m": "x"}))
        );
        st.set_status(rid, "running").unwrap();
        assert_eq!(st.list_runs("bench").unwrap()[0].status, "running");
        assert!(st.list_runs("live").unwrap().is_empty());

        let s = SampleRecord {
            idx: 0,
            text: "t".into(),
            answer: Some("3".into()),
            correct: true,
            prm_steps: Some(vec![0.5, 0.9]),
            tokens: 10,
            seconds: 1.0,
        };
        let none = SampleRecord { idx: 1, answer: None, prm_steps: None, correct: false, ..s.clone() };
        st.add_samples(rid, "q1", "bon", 4, &[s.clone(), none.clone()]).unwrap();
        let got = st.samples(rid, "q1").unwrap();
        assert_eq!(got, vec![s.clone(), none]);
        assert_eq!(got[0].prm(), Some(0.9));

        st.save_rows(rid, &[ResultRow::new("q1", "bon", 4, 1.0, 10, 1.0)]).unwrap();
        st.save_rows(rid, &[ResultRow::new("q1", "bon", 4, 0.5, 10, 1.0)]).unwrap();
        assert_eq!(st.rows(rid).unwrap(), vec![ResultRow::new("q1", "bon", 4, 0.5, 10, 1.0)]);

        st.mark_done(rid, "q1", "pool", 4, Some("L4"), &json!({})).unwrap();
        st.mark_done(rid, "q2", "beam", 4, None, &json!({"failed": "too long"})).unwrap();
        assert_eq!(st.done_items(rid).unwrap().len(), 2);
        assert!(st.done_items(rid).unwrap().contains(&("q1".into(), "pool".into(), 4)));
        assert_eq!(st.failed_count(rid).unwrap(), 1);
    }

    #[test]
    fn reads_a_database_written_by_the_python_app() {
        let dir = std::env::temp_dir().join(format!("monkey-store-{}", std::process::id()));
        let path = dir.join("t.db");
        {
            let conn = Connection::open({
                std::fs::create_dir_all(&dir).unwrap();
                &path
            })
            .unwrap();
            conn.execute_batch(SCHEMA).unwrap();
            // Rows as Python's json.dumps writes them.
            conn.execute(
                "INSERT INTO runs (created, kind, status, config_json, lock_json) VALUES (1.5, 'bench', 'running', \
                 '{\"per_level\": 1, \"mock\": true}', '{\"sampling\": {\"temperature\": 0.7}}')",
                [],
            )
            .unwrap();
            conn.execute("INSERT INTO samples VALUES (1,'q','bon',4,0,'t',NULL,0,'null',3,0.5)", []).unwrap();
        }
        let st = Store::open(&path).unwrap();
        let run = st.get_run(1).unwrap().unwrap();
        assert_eq!(run.config["per_level"], 1);
        assert_eq!(run.lock["sampling"]["temperature"], 0.7);
        assert_eq!(st.samples(1, "q").unwrap()[0].prm_steps, None);
        drop(st);
        let _ = std::fs::remove_dir_all(dir);
    }

    fn sample() -> SampleRecord {
        SampleRecord {
            idx: 0,
            text: "t".into(),
            answer: Some("3".into()),
            correct: true,
            prm_steps: None,
            tokens: 10,
            seconds: 1.0,
        }
    }

    #[test]
    fn finish_item_writes_everything_or_nothing() {
        let st = Store::in_memory().unwrap();
        let rid = st.create_run("bench", &json!({}), &json!({})).unwrap();
        let row = ResultRow::new("q", "beam", 4, 1.0, 10, 1.0);
        st.finish_item(rid, "q", "beam", 4, &[sample()], std::slice::from_ref(&row), Some("L4"), &json!({})).unwrap();
        assert_eq!((st.samples(rid, "q").unwrap().len(), st.rows(rid).unwrap().len()), (1, 1));
        assert_eq!(st.done_items(rid).unwrap().len(), 1);

        // The done marker fails: the samples and rows written before it must not stay.
        st.with(|db| {
            db.execute_batch(
                "CREATE TRIGGER no_done BEFORE INSERT ON items_done BEGIN SELECT RAISE(ABORT, 'boom'); END;",
            )
        })
        .unwrap();
        let row2 = ResultRow::new("q2", "beam", 4, 0.0, 10, 1.0);
        assert!(st.finish_item(rid, "q2", "beam", 4, &[sample()], &[row2], None, &json!({})).is_err());
        assert!(st.samples(rid, "q2").unwrap().is_empty());
        assert_eq!(st.rows(rid).unwrap(), vec![row]);
    }

    #[test]
    fn file_databases_use_wal() {
        let dir = std::env::temp_dir().join(format!("monkey-wal-{}", uuid::Uuid::new_v4().simple()));
        let st = Store::open(&dir.join("t.db")).unwrap();
        let mode: String = st.with(|db| db.query_row("PRAGMA journal_mode", [], |r| r.get(0))).unwrap();
        assert_eq!(mode, "wal");
        drop(st);
        let _ = std::fs::remove_dir_all(dir);
    }
}
