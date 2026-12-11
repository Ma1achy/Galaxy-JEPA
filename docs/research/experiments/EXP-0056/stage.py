from pathlib import Path
import sys

source, destination = map(Path, sys.argv[1:])
text = source.read_text()
def replace(old, new):
    global text
    assert text.count(old) == 1, old
    text = text.replace(old,new)
replace('function wrapAnglePi(a: number): number {','''// Preserve in-range draws. The conditional survival ratio turns each
// rejected Gamma(2,1) draw into a uniform variate, without a new RNG stream.
function truncatedDiscRadius(unitRadius: number, scale: number, limit: number): number {
  const radius = unitRadius * scale;
  if (radius <= limit) return radius;
  const cap = limit / scale;
  const logSurvivalAtCap = Math.log1p(cap) - cap;
  const uniform = -Math.expm1(Math.log1p(unitRadius) - unitRadius - logSurvivalAtCap);
  const targetLogSurvival = Math.log1p(uniform * Math.expm1(logSurvivalAtCap));
  let lo = 0;
  let hi = cap;
  for (let i = 0; i < 24; i++) {
    const mid = (lo + hi) * 0.5;
    if (Math.log1p(mid) - mid > targetLogSurvival) lo = mid;
    else hi = mid;
  }
  return (lo + hi) * 0.5 * scale;
}

function wrapAnglePi(a: number): number {''')
replace('Math.min(-(Math.log(u1) + Math.log(u2)) * 0.56, 4.4)','truncatedDiscRadius(-(Math.log(u1) + Math.log(u2)), 0.56, 4.4)')
replace('Math.min(-(Math.log(u1) + Math.log(u2)) * 0.52, 3.55 - Math.min(rMin, 2.5))','truncatedDiscRadius(-(Math.log(u1) + Math.log(u2)), 0.52, 3.55 - Math.min(rMin, 2.5))')
destination.write_text(text)
