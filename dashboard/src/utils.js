export const percent = v => `${(v*100).toFixed(1)}%`;
export function query(filters){return new URLSearchParams(filters).toString();}
export function metricRows(metrics){return Object.entries(metrics.test).map(([name,m])=>({name:name.replaceAll('_',' '),...m}));}
