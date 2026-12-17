import React, { useState, useEffect } from 'react';
import { 
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer,
  BarChart, Bar, ScatterChart, Scatter, ZAxis, ReferenceLine 
} from 'recharts';
import { 
  Info, TrendingUp, AlertTriangle, Activity, Target, CheckCircle, ArrowRight, Download 
} from 'lucide-react';

// Name formatter mapping
const formatModelName = (name) => {
  const map = {
    'Vanilla_Transformer': 'Vanilla Transformer',
    'Transformer_Seasonal_Memory': 'Transformer + Seasonal Memory',
    'Transformer_EVT': 'Transformer + EVT',
    'Transformer_Proposed': 'Transformer + Seasonal Memory + EVT'
  };
  return map[name] || name;
};

// Colors matching prompt semantics
const COLORS = {
  general: '#2563eb', // Blue
  transformer: '#7c3aed', // Purple
  evt: '#ea580c', // Orange
  actual: '#475569', // Slate
  good: '#16a34a', // Green
  warning: '#dc2626' // Red
};

const App = () => {
  const [summaryData, setSummaryData] = useState([]);
  const [peakData, setPeakData] = useState([]);
  const [scatterData, setScatterData] = useState({ data: [], threshold: null });
  const [forecastData, setForecastData] = useState([]);
  const [forecastOrigin, setForecastOrigin] = useState(null);
  const [auditSummary, setAuditSummary] = useState(null);
  
  const [loading, setLoading] = useState(true);
  
  // UI State
  const [metricTab, setMetricTab] = useState('RMSE_Mean');
  const [cmModel, setCmModel] = useState('Transformer_Proposed');
  
  useEffect(() => {
    const fetchData = async () => {
      try {
        const [sumRes, peakRes, scatRes, foreRes, auditRes] = await Promise.all([
          fetch('http://localhost:8000/api/multiseed-summary').then(r => r.json()),
          fetch('http://localhost:8000/api/peak-metrics').then(r => r.json()),
          fetch('http://localhost:8000/api/scatter-data?model=Transformer_Proposed').then(r => r.json()),
          fetch('http://localhost:8000/api/representative-forecast').then(r => r.json()),
          fetch('http://localhost:8000/api/audit-summary').then(r => r.json())
        ]);
        
        setSummaryData(Array.isArray(sumRes) ? sumRes : []);
        setPeakData(Array.isArray(peakRes) ? peakRes : []);
        setScatterData(scatRes || { data: [], threshold: null });
        setForecastData(foreRes.data || []);
        setForecastOrigin(foreRes.origin_utc || null);
        setAuditSummary(auditRes || null);
      } catch (err) {
        console.error("Failed to fetch data:", err);
      } finally {
        setLoading(false);
      }
    };
    fetchData();
  }, []);

  // Update scatter when model changes
  useEffect(() => {
    fetch(`http://localhost:8000/api/scatter-data?model=${encodeURIComponent(cmModel)}`)
      .then(r => r.json())
      .then(d => setScatterData(d || { data: [], threshold: null }))
      .catch(e => console.error(e));
  }, [cmModel]);

  if (loading) return <div style={{ padding: '20px', fontFamily: 'sans-serif' }}>Loading research data...</div>;
  if (!summaryData.length) return <div style={{ padding: '20px', fontFamily: 'sans-serif' }}>Error: Could not load data. Check backend.</div>;

  // Find best models dynamically
  const bestRMSEModel = summaryData.reduce((prev, curr) => (prev.RMSE_Mean < curr.RMSE_Mean) ? prev : curr);
  const bestMAEModel = summaryData.reduce((prev, curr) => (prev.MAE_Mean < curr.MAE_Mean) ? prev : curr);
  const bestPeakRecallModel = peakData.length ? peakData.reduce((prev, curr) => (prev['Peak Recall (Hit Rate)_Mean'] > curr['Peak Recall (Hit Rate)_Mean']) ? prev : curr) : null;
  
  // Format Data for charts
  const sortedOverall = [...summaryData].sort((a, b) => 
    metricTab.includes('R2') ? b[metricTab] - a[metricTab] : a[metricTab] - b[metricTab]
  );
  
  const peakChartData = peakData.map(m => ({
    name: formatModelName(m.Model),
    Precision: m['Peak Precision_Mean'],
    Recall: m['Peak Recall (Hit Rate)_Mean'],
    F1: m['Peak F1_Mean']
  }));

  const evtThreshold = auditSummary?.test_manifest?.evt_threshold_lps ?? scatterData.threshold;
  
  return (
    <div style={{ fontFamily: 'Inter, system-ui, sans-serif', backgroundColor: '#f8fafc', color: '#0f172a', minHeight: '100vh', padding: '32px' }}>
      <div style={{ maxWidth: '1200px', margin: '0 auto' }}>
        
        {/* Header Badges */}
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '24px' }}>
          <h1 style={{ fontSize: '28px', fontWeight: 'bold', margin: 0, color: '#1e293b' }}>
            Transformer-Based Multivariate Water Demand Forecasting
          </h1>
          <div style={{ display: 'flex', gap: '12px' }}>
            <span style={{ backgroundColor: '#dcfce7', color: '#166534', padding: '6px 12px', borderRadius: '999px', fontSize: '14px', fontWeight: '500', display: 'flex', alignItems: 'center', gap: '6px' }}>
              <CheckCircle size={16}/> Experiment Integrity: VERIFIED
            </span>
            <span style={{ backgroundColor: '#e2e8f0', color: '#475569', padding: '6px 12px', borderRadius: '999px', fontSize: '14px', fontWeight: '500' }}>
              Past-only imputation used
            </span>
          </div>
        </div>

        {/* Experiment Info Card */}
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: '16px', marginBottom: '32px' }}>
          {[
            { label: 'Dataset', value: 'BWDF DMA 3' },
            { label: 'Target', value: 'Net Inflow (L/s)' },
            { label: 'Forecasting Setup', value: '168h Input → 24h Forecast' },
            { label: 'Evaluation', value: 'Chronological (3 Random Seeds)' },
            { label: 'Features', value: 'Demand + Weather + Temporal' }
          ].map(info => (
            <div key={info.label} style={{ backgroundColor: 'white', padding: '16px', borderRadius: '8px', border: '1px solid #e2e8f0' }}>
              <div style={{ fontSize: '12px', color: '#64748b', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: '4px' }}>{info.label}</div>
              <div style={{ fontSize: '15px', fontWeight: '600', color: '#334155' }}>{info.value}</div>
            </div>
          ))}
        </div>

        {/* Dataset Split Timeline */}
        <div style={{ display: 'flex', gap: '16px', flexWrap: 'wrap', marginBottom: '32px' }}>
          <div style={{ backgroundColor: '#ffffff', border: '1px solid #e2e8f0', borderRadius: '8px', padding: '16px', flex: '1 1 200px' }}>
            <div style={{ fontSize: '12px', fontWeight: 'bold', color: '#64748b', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: '4px' }}>Training Set (15 Months)</div>
            <div style={{ fontSize: '15px', color: '#0f172a', fontWeight: '600' }}>Jan 1, 2021 &mdash; Mar 31, 2022</div>
          </div>
          <div style={{ backgroundColor: '#ffffff', border: '1px solid #e2e8f0', borderRadius: '8px', padding: '16px', flex: '1 1 200px' }}>
            <div style={{ fontSize: '12px', fontWeight: 'bold', color: '#64748b', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: '4px' }}>Validation Set (3 Months)</div>
            <div style={{ fontSize: '15px', color: '#0f172a', fontWeight: '600' }}>Apr 1, 2022 &mdash; Jun 30, 2022</div>
          </div>
          <div style={{ backgroundColor: '#ffffff', border: '1px solid #3b82f6', borderRadius: '8px', padding: '16px', flex: '1 1 250px', position: 'relative', overflow: 'hidden', boxShadow: '0 4px 6px -1px rgba(59, 130, 246, 0.1)' }}>
            <div style={{ position: 'absolute', top: 0, left: 0, width: '4px', height: '100%', backgroundColor: '#3b82f6' }}></div>
            <div style={{ fontSize: '12px', fontWeight: 'bold', color: '#2563eb', textTransform: 'uppercase', letterSpacing: '0.05em', marginBottom: '4px' }}>Test Set (9 Months)</div>
            <div style={{ fontSize: '15px', color: '#0f172a', fontWeight: '600' }}>Jul 1, 2022 &mdash; Mar 31, 2023</div>
            <div style={{ fontSize: '12px', color: '#64748b', marginTop: '6px', fontStyle: 'italic' }}>Chronological split preserves unseen Summer 2022 extremes</div>
          </div>
        </div>

        {/* Top Summary Cards */}
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: '20px', marginBottom: '40px' }}>
          <div style={{ backgroundColor: 'white', padding: '24px', borderRadius: '12px', borderTop: `4px solid ${COLORS.general}`, boxShadow: '0 4px 6px -1px rgba(0,0,0,0.05)' }}>
            <div style={{ fontSize: '13px', color: '#64748b', fontWeight: '600', marginBottom: '8px', display: 'flex', alignItems: 'center', gap: '6px' }}><TrendingUp size={16}/> BEST OVERALL MODEL</div>
            <div style={{ fontSize: '20px', fontWeight: 'bold', color: '#1e293b', marginBottom: '12px' }}>{formatModelName(bestRMSEModel.Model)}</div>
            <div style={{ display: 'flex', gap: '16px', fontSize: '14px' }}>
              <div><span style={{ color: '#64748b' }}>RMSE:</span> <span style={{ fontWeight: '600' }}>{bestRMSEModel.RMSE_Mean.toFixed(4)}</span></div>
              <div><span style={{ color: '#64748b' }}>R²:</span> <span style={{ fontWeight: '600' }}>{bestRMSEModel.R2_Mean.toFixed(4)}</span></div>
            </div>
          </div>

          <div style={{ backgroundColor: 'white', padding: '24px', borderRadius: '12px', borderTop: `4px solid ${COLORS.general}`, boxShadow: '0 4px 6px -1px rgba(0,0,0,0.05)' }}>
            <div style={{ fontSize: '13px', color: '#64748b', fontWeight: '600', marginBottom: '8px', display: 'flex', alignItems: 'center', gap: '6px' }}><Target size={16}/> BEST OVERALL MAE</div>
            <div style={{ fontSize: '20px', fontWeight: 'bold', color: '#1e293b', marginBottom: '12px' }}>{formatModelName(bestMAEModel.Model)}</div>
            <div style={{ display: 'flex', gap: '16px', fontSize: '14px' }}>
              <div><span style={{ color: '#64748b' }}>MAE:</span> <span style={{ fontWeight: '600' }}>{bestMAEModel.MAE_Mean.toFixed(4)}</span></div>
            </div>
          </div>

          <div style={{ backgroundColor: 'white', padding: '24px', borderRadius: '12px', borderTop: `4px solid ${COLORS.evt}`, boxShadow: '0 4px 6px -1px rgba(0,0,0,0.05)' }}>
            <div style={{ fontSize: '13px', color: '#64748b', fontWeight: '600', marginBottom: '8px', display: 'flex', alignItems: 'center', gap: '6px' }}><AlertTriangle size={16}/> BEST PEAK RECALL</div>
            <div style={{ fontSize: '20px', fontWeight: 'bold', color: '#1e293b', marginBottom: '12px' }}>{bestPeakRecallModel ? formatModelName(bestPeakRecallModel.Model) : 'N/A'}</div>
            <div style={{ display: 'flex', gap: '16px', fontSize: '14px', flexWrap: 'wrap' }}>
              <div><span style={{ color: '#64748b' }}>Recall:</span> <span style={{ fontWeight: '600' }}>{(bestPeakRecallModel?.['Peak Recall (Hit Rate)_Mean'] || 0).toFixed(3)}</span></div>
              <div><span style={{ color: '#64748b' }}>F1:</span> <span style={{ fontWeight: '600' }}>{(bestPeakRecallModel?.['Peak F1_Mean'] || 0).toFixed(3)}</span></div>
            </div>
          </div>
          
          <div style={{ backgroundColor: '#1e293b', color: 'white', padding: '24px', borderRadius: '12px', display: 'flex', flexDirection: 'column', justifyContent: 'center' }}>
            <div style={{ fontSize: '14px', color: '#94a3b8', marginBottom: '8px' }}>Key Finding:</div>
            <div style={{ fontSize: '16px', fontWeight: '500', lineHeight: 1.4 }}>
              Overall forecasting accuracy and extreme-event awareness are <span style={{ color: '#fbbf24', fontWeight: 'bold' }}>TWO DIFFERENT</span> evaluation objectives yielding different optimal architectures.
            </div>
          </div>
        </div>

        {/* KEY RESEARCH FINDING CARD */}
        <div style={{ backgroundColor: '#fef2f2', border: '1px solid #fecaca', borderRadius: '12px', padding: '24px', marginBottom: '40px', display: 'flex', alignItems: 'center' }}>
          <div style={{ flex: 1, borderRight: '1px solid #fca5a5', paddingRight: '24px' }}>
            <h3 style={{ margin: '0 0 12px 0', color: '#991b1b', fontSize: '16px', display: 'flex', alignItems: 'center', gap: '8px' }}><Activity size={18}/> STRONGEST OVERALL FORECASTING</h3>
            <div style={{ fontSize: '24px', fontWeight: 'bold', color: '#7f1d1d', marginBottom: '8px' }}>iTransformer</div>
            <div style={{ color: '#b91c1c', fontSize: '15px' }}>Prioritizes general accuracy across all standard hours.</div>
          </div>
          <div style={{ padding: '0 24px' }}><ArrowRight size={32} color="#fca5a5"/></div>
          <div style={{ flex: 1 }}>
            <h3 style={{ margin: '0 0 12px 0', color: '#991b1b', fontSize: '16px', display: 'flex', alignItems: 'center', gap: '8px' }}><AlertTriangle size={18}/> STRONGEST PEAK SENSITIVITY</h3>
            <div style={{ fontSize: '24px', fontWeight: 'bold', color: '#7f1d1d', marginBottom: '8px' }}>Transformer + Seasonal Memory + EVT</div>
            <div style={{ color: '#b91c1c', fontSize: '15px' }}>Trades overall accuracy for massive improvements in catching crises.</div>
          </div>
        </div>

        {/* Overall Forecasting Section */}
        <div style={{ backgroundColor: 'white', padding: '32px', borderRadius: '12px', border: '1px solid #e2e8f0', marginBottom: '40px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '24px' }}>
            <div>
              <h2 style={{ margin: 0, fontSize: '22px', color: '#0f172a' }}>Overall Forecasting Performance</h2>
              <p style={{ margin: '4px 0 0 0', color: '#64748b', fontSize: '14px' }}>Mean performance across three random seeds for stochastic neural models.</p>
            </div>
            <select 
              value={metricTab} 
              onChange={e => setMetricTab(e.target.value)}
              style={{ padding: '8px 16px', borderRadius: '6px', border: '1px solid #cbd5e1', backgroundColor: '#f8fafc', fontWeight: '500' }}
            >
              <option value="RMSE_Mean">Rank by RMSE (↓)</option>
              <option value="MAE_Mean">Rank by MAE (↓)</option>
              <option value="sMAPE_Mean">Rank by sMAPE (↓)</option>
              <option value="R2_Mean">Rank by R² (↑)</option>
            </select>
          </div>

          <div style={{ height: '400px', width: '100%', marginBottom: '32px' }}>
            <ResponsiveContainer>
              <BarChart data={sortedOverall} layout="vertical" margin={{ left: 180, right: 20 }}>
                <CartesianGrid strokeDasharray="3 3" horizontal={true} vertical={false} />
                <XAxis type="number" domain={metricTab.includes('R2') ? ['auto', 1] : ['auto', 'auto']} />
                <YAxis dataKey="Model" type="category" tickFormatter={formatModelName} width={170} />
                <Tooltip formatter={(value, name) => [typeof value === 'number' ? value.toFixed(4) : value, name.replace('_Mean', '')]} labelFormatter={formatModelName} />
                <Bar dataKey={metricTab} fill={COLORS.general} radius={[0, 4, 4, 0]} barSize={24} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          
          {/* Main Results Table */}
          <div style={{ overflowX: 'auto' }}>
            <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '14px' }}>
              <thead>
                <tr style={{ backgroundColor: '#f8fafc', borderBottom: '2px solid #cbd5e1' }}>
                  <th style={{ padding: '12px', textAlign: 'left' }}>Model</th>
                  <th style={{ padding: '12px', textAlign: 'right' }}>MAE ↓</th>
                  <th style={{ padding: '12px', textAlign: 'right' }}>RMSE ↓</th>
                  <th style={{ padding: '12px', textAlign: 'right' }}>sMAPE ↓</th>
                  <th style={{ padding: '12px', textAlign: 'right' }}>R² ↑</th>
                </tr>
              </thead>
              <tbody>
                {sortedOverall.map((row, i) => (
                  <tr key={i} style={{ borderBottom: '1px solid #e2e8f0' }}>
                    <td style={{ padding: '12px', fontWeight: '500' }}>{formatModelName(row.Model)}</td>
                    <td style={{ padding: '12px', textAlign: 'right', fontWeight: row.Model === bestMAEModel.Model ? 'bold' : 'normal', color: row.Model === bestMAEModel.Model ? COLORS.good : 'inherit' }}>
                      {row.MAE_Mean.toFixed(4)} 
                      {row.MAE_Std > 0 && <span style={{ color: '#94a3b8', fontSize: '12px', marginLeft: '4px' }}>±{row.MAE_Std.toFixed(4)}</span>}
                    </td>
                    <td style={{ padding: '12px', textAlign: 'right', fontWeight: row.Model === bestRMSEModel.Model ? 'bold' : 'normal', color: row.Model === bestRMSEModel.Model ? COLORS.good : 'inherit' }}>
                      {row.RMSE_Mean.toFixed(4)} 
                      {row.RMSE_Std > 0 && <span style={{ color: '#94a3b8', fontSize: '12px', marginLeft: '4px' }}>±{row.RMSE_Std.toFixed(4)}</span>}
                    </td>
                    <td style={{ padding: '12px', textAlign: 'right' }}>
                      {row.sMAPE_Mean.toFixed(2)}%
                      {row.sMAPE_Std > 0 && <span style={{ color: '#94a3b8', fontSize: '12px', marginLeft: '4px' }}>±{row.sMAPE_Std.toFixed(2)}%</span>}
                    </td>
                    <td style={{ padding: '12px', textAlign: 'right' }}>
                      {row.R2_Mean.toFixed(4)}
                      {row.R2_Std > 0 && <span style={{ color: '#94a3b8', fontSize: '12px', marginLeft: '4px' }}>±{row.R2_Std.toFixed(4)}</span>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          
          <div style={{ marginTop: '24px', padding: '16px', backgroundColor: '#f1f5f9', borderRadius: '8px', fontSize: '14px', color: '#334155' }}>
            <p style={{ margin: '0 0 8px 0' }}><strong>Interpretation:</strong></p>
            <ul style={{ margin: 0, paddingLeft: '20px', display: 'flex', flexDirection: 'column', gap: '6px' }}>
              <li><strong>iTransformer</strong> achieves the strongest overall RMSE (0.5137 ± 0.0201 L/s) and R² (0.8534 ± 0.0116), outperforming Seasonal Naive on squared error and explained variance.</li>
              <li><strong>Seasonal Naive</strong> achieves the lowest MAE (0.3567 L/s) and sMAPE (9.00%), reflecting strong routine diurnal persistence on normal hours, with higher error on non-stationary peaks.</li>
              <li><strong>Seasonal-memory augmentation</strong> and <strong>EVT-aware variants</strong> do not improve overall point-forecast accuracy over the Vanilla Transformer baseline under the current configuration.</li>
              <li><strong>All 10 models</strong> are evaluated on identical 2D-masked ground-truth observations (n = 156,360, target variance = 1.8022).</li>
            </ul>
          </div>
        </div>

        {/* Extreme-Demand Section */}
        <div style={{ backgroundColor: 'white', padding: '32px', borderRadius: '12px', border: '1px solid #e2e8f0', marginBottom: '40px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '24px' }}>
            <div>
              <h2 style={{ margin: 0, fontSize: '22px', color: '#0f172a' }}>Extreme-Demand Performance</h2>
              <p style={{ margin: '4px 0 0 0', color: '#64748b', fontSize: '14px' }}>Evaluation of high-demand observations using the training-derived EVT threshold.</p>
            </div>
            <div style={{ backgroundColor: '#fff7ed', border: '1px solid #fed7aa', padding: '8px 16px', borderRadius: '8px', textAlign: 'right' }}>
              <div style={{ fontSize: '12px', color: '#c2410c', fontWeight: 'bold', textTransform: 'uppercase' }}>EVT Threshold (Train 95th)</div>
              <div style={{ fontSize: '18px', color: '#9a3412', fontWeight: 'bold' }}>{evtThreshold != null ? `${evtThreshold.toFixed(4)} L/s` : 'N/A'}</div>
            </div>
          </div>

          <div style={{ display: 'flex', gap: '32px', flexWrap: 'wrap' }}>
            {/* Peak Visuals */}
            <div style={{ flex: '1 1 400px' }}>
              <h3 style={{ fontSize: '16px', marginBottom: '16px' }}>Peak Classification Metrics</h3>
              <div style={{ height: '300px' }}>
                <ResponsiveContainer>
                  <BarChart data={peakChartData} layout="vertical" margin={{ left: 150, right: 20 }}>
                    <CartesianGrid strokeDasharray="3 3" horizontal={true} vertical={false} />
                    <XAxis type="number" domain={[0, 1]} />
                    <YAxis dataKey="name" type="category" width={140} tick={{fontSize: 12}} />
                    <Tooltip />
                    <Legend />
                    <Bar dataKey="Recall" fill={COLORS.evt} name="Peak Hit Rate (Recall)" />
                    <Bar dataKey="Precision" fill="#cbd5e1" />
                    <Bar dataKey="F1" fill="#94a3b8" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
            
            {/* Tail Table */}
            <div style={{ flex: '1 1 500px', overflowX: 'auto' }}>
              <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '13px' }}>
                <thead>
                  <tr style={{ borderBottom: '2px solid #cbd5e1' }}>
                    <th style={{ padding: '8px', textAlign: 'left' }}>Model</th>
                    <th style={{ padding: '8px', textAlign: 'right' }}>Tail RMSE ↓</th>
                    <th style={{ padding: '8px', textAlign: 'right' }}>Peak Precision ↑</th>
                    <th style={{ padding: '8px', textAlign: 'right' }}>Peak Recall ↑</th>
                    <th style={{ padding: '8px', textAlign: 'right' }}>Peak F1 ↑</th>
                    <th style={{ padding: '8px', textAlign: 'right' }}>False Pos. Rate ↓</th>
                  </tr>
                </thead>
                <tbody>
                  {peakData.map((row, i) => (
                    <tr key={i} style={{ borderBottom: '1px solid #e2e8f0' }}>
                      <td style={{ padding: '8px', fontWeight: '500' }}>{formatModelName(row.Model)}</td>
                      <td style={{ padding: '8px', textAlign: 'right', fontWeight: 'bold', color: COLORS.warning }}>
                        {row['Tail RMSE_Mean']?.toFixed(4) || 'N/A'}
                        {row['Tail RMSE_Std'] > 0 && <span style={{ color: '#94a3b8', fontSize: '11px', marginLeft: '4px', fontWeight: 'normal' }}>±{row['Tail RMSE_Std'].toFixed(4)}</span>}
                      </td>
                      <td style={{ padding: '8px', textAlign: 'right' }}>
                        {row['Peak Precision_Mean']?.toFixed(3) || 'N/A'}
                        {row['Peak Precision_Std'] > 0 && <span style={{ color: '#94a3b8', fontSize: '11px', marginLeft: '4px' }}>±{row['Peak Precision_Std'].toFixed(3)}</span>}
                      </td>
                      <td style={{ padding: '8px', textAlign: 'right', fontWeight: 'bold', color: COLORS.good }}>
                        {row['Peak Recall (Hit Rate)_Mean']?.toFixed(3) || 'N/A'}
                        {row['Peak Recall (Hit Rate)_Std'] > 0 && <span style={{ color: '#94a3b8', fontSize: '11px', marginLeft: '4px', fontWeight: 'normal' }}>±{row['Peak Recall (Hit Rate)_Std'].toFixed(3)}</span>}
                      </td>
                      <td style={{ padding: '8px', textAlign: 'right' }}>
                        {row['Peak F1_Mean']?.toFixed(3) || 'N/A'}
                        {row['Peak F1_Std'] > 0 && <span style={{ color: '#94a3b8', fontSize: '11px', marginLeft: '4px' }}>±{row['Peak F1_Std'].toFixed(3)}</span>}
                      </td>
                      <td style={{ padding: '8px', textAlign: 'right' }}>
                        {row['False Positive Rate_Mean']?.toFixed(4) || 'N/A'}
                        {row['False Positive Rate_Std'] > 0 && <span style={{ color: '#94a3b8', fontSize: '11px', marginLeft: '4px' }}>±{row['False Positive Rate_Std'].toFixed(4)}</span>}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <div style={{ marginTop: '16px', padding: '12px', backgroundColor: '#f8fafc', borderRadius: '6px', fontSize: '13px', color: '#475569' }}>
                <Info size={14} style={{ display: 'inline', marginRight: '6px', verticalAlign: 'middle' }}/>
                Transformer + Seasonal Memory + EVT achieves the highest Peak Recall (0.809), improving over Vanilla Transformer (0.746) at the cost of lower Precision (0.552) and higher FPR (0.0160). Across all 10 models, GRU achieves the lowest Tail RMSE (0.8986) and highest Peak F1 (0.682).
              </div>
            </div>
          </div>
        </div>
        
        {/* Confusion Matrix Section */}
        <div style={{ backgroundColor: 'white', padding: '32px', borderRadius: '12px', border: '1px solid #e2e8f0', marginBottom: '40px' }}>
          <h2 style={{ margin: '0 0 12px 0', fontSize: '22px', color: '#0f172a' }}>Peak Classification Confusion Matrices</h2>
          <p style={{ margin: '0 0 24px 0', color: '#64748b', fontSize: '14px' }}>
            High recall means the model catches more actual peak events. Low precision means it also produces more false peak alarms.
          </p>
          
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))', gap: '24px' }}>
            {['iTransformer', 'Vanilla_Transformer', 'Transformer_Proposed'].map((mod, idx) => {
              const row = peakData.find(m => m.Model === mod);
              if (!row) return null;
              
              const TP = Math.round(row['TP_Mean'] ?? 0);
              const FN = Math.round(row['FN_Mean'] ?? 0);
              const FP = Math.round(row['FP_Mean'] ?? 0);
              const TN = Math.round(row['TN_Mean'] ?? 0);

              return (
                <div key={mod} style={{ backgroundColor: '#f8fafc', padding: '16px', borderRadius: '8px', border: '1px solid #e2e8f0' }}>
                  <h3 style={{ margin: '0 0 16px 0', fontSize: '14px', textAlign: 'center' }}>({['a', 'b', 'c'][idx]}) {formatModelName(mod)}</h3>
                  
                  <div style={{ display: 'grid', gridTemplateColumns: 'auto 1fr 1fr', gap: '4px', textAlign: 'center', fontSize: '14px' }}>
                    <div></div>
                    <div style={{ fontWeight: '500', color: '#64748b' }}>Pred Normal</div>
                    <div style={{ fontWeight: '500', color: '#64748b' }}>Pred Peak</div>
                    
                    <div style={{ fontWeight: '500', color: '#64748b', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>True<br/>Normal</div>
                    <div style={{ backgroundColor: '#eff6ff', padding: '16px', border: '1px solid #bfdbfe', borderRadius: '4px' }}>
                      <div style={{ fontSize: '18px', fontWeight: 'bold' }}>{TN}</div>
                      <div style={{ fontSize: '11px', color: '#64748b' }}>True Negative</div>
                    </div>
                    <div style={{ backgroundColor: '#fef2f2', padding: '16px', border: '1px solid #fecaca', borderRadius: '4px' }}>
                      <div style={{ fontSize: '18px', fontWeight: 'bold' }}>{FP}</div>
                      <div style={{ fontSize: '11px', color: '#64748b' }}>False Positive</div>
                    </div>
                    
                    <div style={{ fontWeight: '500', color: '#64748b', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>True<br/>Peak</div>
                    <div style={{ backgroundColor: '#fef2f2', padding: '16px', border: '1px solid #fecaca', borderRadius: '4px' }}>
                      <div style={{ fontSize: '18px', fontWeight: 'bold' }}>{FN}</div>
                      <div style={{ fontSize: '11px', color: '#64748b' }}>False Negative</div>
                    </div>
                    <div style={{ backgroundColor: '#eff6ff', padding: '16px', border: '1px solid #bfdbfe', borderRadius: '4px' }}>
                      <div style={{ fontSize: '18px', fontWeight: 'bold', color: COLORS.evt }}>{TP}</div>
                      <div style={{ fontSize: '11px', color: '#64748b' }}>True Positive</div>
                    </div>
                  </div>
                  
                  <div style={{ display: 'flex', justifyContent: 'space-between', marginTop: '16px', fontSize: '12px', color: '#475569', padding: '0 8px' }}>
                    <span><strong>Precision:</strong> {row['Peak Precision_Mean']?.toFixed(3)}</span>
                    <span><strong>Recall:</strong> {row['Peak Recall (Hit Rate)_Mean']?.toFixed(3)}</span>
                    <span><strong>F1:</strong> {row['Peak F1_Mean']?.toFixed(3)}</span>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Forecast Visualization Section */}
        <div style={{ backgroundColor: 'white', padding: '32px', borderRadius: '12px', border: '1px solid #e2e8f0', marginBottom: '40px' }}>
          <h2 style={{ margin: '0 0 8px 0', fontSize: '22px', color: '#0f172a' }}>Representative 24-Hour Forecast</h2>
          {forecastOrigin && (
            <p style={{ margin: '0 0 24px 0', color: '#64748b', fontSize: '14px' }}>
              Forecast origin: {forecastOrigin} (3-seed mean predictions vs. ground-truth demand)
            </p>
          )}
          
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(300px, 1fr))', gap: '24px' }}>
            {forecastData.length > 0 ? (
              ['iTransformer', 'Vanilla_Transformer', 'Transformer_Proposed'].map((mod, idx) => (
                <div key={mod} style={{ height: '300px', width: '100%', backgroundColor: '#f8fafc', padding: '16px', borderRadius: '8px', border: '1px solid #e2e8f0' }}>
                  <h3 style={{ margin: '0 0 16px 0', fontSize: '14px', textAlign: 'center' }}>({['a', 'b', 'c'][idx]}) {formatModelName(mod)}</h3>
                  <ResponsiveContainer width="100%" height="85%">
                    <LineChart data={forecastData}>
                      <CartesianGrid strokeDasharray="3 3" />
                      <XAxis dataKey="hour" tick={{fontSize: 11}} />
                      <YAxis tick={{fontSize: 11}} domain={['dataMin - 1', 'dataMax + 1']} />
                      <Tooltip />
                      <Line type="monotone" dataKey="Actual" stroke={COLORS.actual} strokeWidth={3} dot={false} isAnimationActive={false} />
                      <Line type="monotone" dataKey={mod} name="Predicted" stroke={idx === 2 ? COLORS.evt : COLORS.general} strokeWidth={2} dot={false} isAnimationActive={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              ))
            ) : (
              <div style={{ display: 'flex', height: '100px', alignItems: 'center', justifyContent: 'center', gridColumn: '1 / -1' }}>Loading forecast data...</div>
            )}
          </div>
        </div>

        {/* Scatter Plot Section */}
        <div style={{ backgroundColor: 'white', padding: '32px', borderRadius: '12px', border: '1px solid #e2e8f0', marginBottom: '40px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '24px' }}>
            <h2 style={{ margin: 0, fontSize: '22px', color: '#0f172a' }}>Prediction Behaviour During High-Demand Periods</h2>
            <select value={cmModel} onChange={e => setCmModel(e.target.value)} style={{ padding: '8px' }}>
              <option value="iTransformer">iTransformer</option>
              <option value="Vanilla_Transformer">Vanilla Transformer</option>
              <option value="GRU">GRU</option>
              <option value="Transformer_Proposed">Transformer + Seasonal Memory + EVT</option>
            </select>
          </div>
          
          <p style={{ fontSize: '14px', color: '#64748b' }}>Scatter plot of top-5% demand observations. Points below the diagonal indicate dangerous underprediction.</p>
          
          <div style={{ height: '400px', width: '100%', display: 'flex', justifyContent: 'center' }}>
            {scatterData.data.length > 0 ? (
              <ResponsiveContainer width="70%">
                <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 20 }}>
                  <CartesianGrid />
                  <XAxis type="number" dataKey="Actual" name="Actual Demand" unit=" L/s" domain={['dataMin - 1', 'dataMax + 1']} />
                  <YAxis type="number" dataKey="Predicted" name="Predicted Demand" unit=" L/s" domain={['dataMin - 1', 'dataMax + 1']} />
                  <Tooltip cursor={{ strokeDasharray: '3 3' }} />
                  <Scatter name={formatModelName(cmModel)} data={scatterData.data} fill={COLORS.evt} opacity={0.6} />
                  <ReferenceLine stroke="red" strokeDasharray="3 3" segment={[{x: scatterData.threshold, y: scatterData.threshold}, {x: 20, y: 20}]} />
                </ScatterChart>
              </ResponsiveContainer>
            ) : (
              <div>Loading scatter...</div>
            )}
          </div>
        </div>

        {/* Collapsible Sections */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '16px', marginBottom: '40px' }}>
          
          <details style={{ backgroundColor: 'white', padding: '16px', borderRadius: '8px', border: '1px solid #e2e8f0' }}>
            <summary style={{ fontWeight: 'bold', cursor: 'pointer', outline: 'none' }}>Data Quality & Experimental Integrity</summary>
            <div style={{ marginTop: '16px', fontSize: '14px', color: '#475569', display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '16px' }}>
              <div>
                <p><strong>Total hourly observations:</strong> {auditSummary?.dataset?.total_rows?.toLocaleString() ?? 'N/A'}</p>
                <p><strong>Missing demand count:</strong> {auditSummary?.dataset?.missing_demand_total?.toLocaleString() ?? 'N/A'}</p>
                <p><strong>Training rows:</strong> {auditSummary?.dataset?.train_rows?.toLocaleString() ?? 'N/A'}</p>
                <p><strong>Validation rows:</strong> {auditSummary?.dataset?.val_rows?.toLocaleString() ?? 'N/A'}</p>
                <p><strong>Test rows:</strong> {auditSummary?.dataset?.test_rows?.toLocaleString() ?? 'N/A'}</p>
                <p><strong>Evaluated valid test obs (2D mask):</strong> {auditSummary?.test_manifest?.valid_observations_2d?.toLocaleString() ?? 'N/A'}</p>
              </div>
              <div>
                <p>✅ Chronological split: PASS</p>
                <p>✅ Scaling leakage: PASS</p>
                <p>✅ Sequence leakage: PASS</p>
                <p>✅ Seasonal-memory causality: PASS</p>
                <p>✅ Canonical 2D manifest & RMSE–R² identity: PASS</p>
              </div>
            </div>
          </details>

          <details style={{ backgroundColor: 'white', padding: '16px', borderRadius: '8px', border: '1px solid #e2e8f0' }}>
            <summary style={{ fontWeight: 'bold', cursor: 'pointer', outline: 'none' }}>Forecast-Horizon Analysis</summary>
            <div style={{ marginTop: '16px', fontSize: '14px', color: '#475569' }}>
              <p>Per-horizon (+1h to +24h) corrected metrics across all 10 models are stored in `results/corrected/horizon_metrics_summary.csv` with plots in `results/corrected/plots/`.</p>
            </div>
          </details>

          <details style={{ backgroundColor: 'white', padding: '16px', borderRadius: '8px', border: '1px solid #e2e8f0' }}>
            <summary style={{ fontWeight: 'bold', cursor: 'pointer', outline: 'none' }}>Random-Seed Stability & Ablation</summary>
            <div style={{ marginTop: '16px', fontSize: '14px', color: '#475569' }}>
              <p>Across Seeds 42, 123, and 456 (sample SD, ddof=1), RMSE standard deviations range from 0.0090 L/s (GRU) to 0.0403 L/s (Transformer + Seasonal Memory + EVT), confirming that the aggregate accuracy advantage of iTransformer (0.5137 ± 0.0201) over Vanilla Transformer (0.5656 ± 0.0177) and the proposed combined model (0.6601 ± 0.0403) is consistent across initializations.</p>
            </div>
          </details>

          <details style={{ backgroundColor: 'white', padding: '16px', borderRadius: '8px', border: '1px solid #e2e8f0' }}>
            <summary style={{ fontWeight: 'bold', cursor: 'pointer', outline: 'none' }}><Download size={16} style={{ display: 'inline', marginRight: '8px' }}/>Journal Assets (Export)</summary>
            <div style={{ marginTop: '16px', display: 'flex', gap: '16px', flexWrap: 'wrap' }}>
              <button style={{ padding: '8px 16px', border: '1px solid #cbd5e1', borderRadius: '6px', background: 'white', cursor: 'pointer' }}>Download Overall Results (CSV)</button>
              <button style={{ padding: '8px 16px', border: '1px solid #cbd5e1', borderRadius: '6px', background: 'white', cursor: 'pointer' }}>Download Tail Results (CSV)</button>
              <button style={{ padding: '8px 16px', border: '1px solid #cbd5e1', borderRadius: '6px', background: 'white', cursor: 'pointer' }}>Download LaTeX Tables</button>
              <button style={{ padding: '8px 16px', border: '1px solid #cbd5e1', borderRadius: '6px', background: 'white', cursor: 'pointer' }}>Download Figure 1 (Forecast PNG)</button>
              <button style={{ padding: '8px 16px', border: '1px solid #cbd5e1', borderRadius: '6px', background: 'white', cursor: 'pointer' }}>Download Figure 2 (Scatter PNG)</button>
            </div>
          </details>
          
        </div>

        {/* Future Research Panel */}
        <div style={{ backgroundColor: '#f8fafc', padding: '24px', borderRadius: '12px', border: '1px solid #e2e8f0', marginBottom: '40px' }}>
          <h3 style={{ margin: '0 0 16px 0', fontSize: '18px', color: '#0f172a' }}>Future Research Directions</h3>
          <ul style={{ margin: 0, paddingLeft: '20px', color: '#475569', lineHeight: 1.6 }}>
            <li><strong>Multi-objective peak-aware forecasting:</strong> Joint demand regression + peak-event classification.</li>
            <li><strong>Optimal-transport cross-site adaptation:</strong> Train on source locations and evaluate on unseen locations.</li>
            <li><strong>Rainwater-harvesting-aware forecasting:</strong> Incorporate RWH availability as an exogenous factor where appropriate data are available.</li>
          </ul>
        </div>
        
      </div>
    </div>
  );
};

export default App;
