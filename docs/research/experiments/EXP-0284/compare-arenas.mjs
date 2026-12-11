export function compareArenas(before, selected, restored, spans, applied) {
  if (before.length !== selected.length || before.length !== restored.length) {
    throw new Error('Full native arena lengths differ');
  }
  let cursor=0, outsideDifferences=0, wrongSelected=0, revertedDifferences=0, selectedDifferences=0;
  for (const {start,words} of spans) {
    if (!Number.isInteger(start)||start<cursor||start+words.length>before.length||!words.length) {
      throw new Error('Invalid external span closure');
    }
    for (let i=cursor;i<start;i++) {
      if (before[i]!==selected[i]) outsideDifferences++;
      if (before[i]!==restored[i]) revertedDifferences++;
    }
    for (let i=0;i<words.length;i++) {
      const j=start+i;
      if (selected[j] !== (applied ? words[i] : before[j])) wrongSelected++;
      if (before[j]!==restored[j]) revertedDifferences++;
      if (before[j]!==selected[j]) selectedDifferences++;
    }
    cursor=start+words.length;
  }
  for (let i=cursor;i<before.length;i++) {
    if (before[i]!==selected[i]) outsideDifferences++;
    if (before[i]!==restored[i]) revertedDifferences++;
  }
  return {fullWords:before.length,outsideDifferences,wrongSelected,revertedDifferences,selectedDifferences,
    passed:outsideDifferences===0&&wrongSelected===0&&revertedDifferences===0};
}
