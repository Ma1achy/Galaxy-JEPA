export function checkLimits(geometry, limits, nativePairs) {
  const { detector_size:size, tile_count:tiles, foreground_each_bytes:fg,
    small_crop_plus_census_bytes:staging, worst_screen_tile_words:words }=geometry.selection;
  const requirements={
    maxTextureDimension2D:size,
    maxBufferSize:Math.max(nativePairs*4,fg,staging),
    maxStorageBufferBindingSize:Math.max(nativePairs*4,fg),
    maxComputeWorkgroupsPerDimension:tiles,
  };
  const failed=Object.entries(requirements).filter(([key,n])=>!(limits[key]>=n))
    .map(([key,n])=>({key,required:n,actual:limits[key]??null}));
  if(nativePairs<words)failed.push({key:'nativePairs',required:words,actual:nativePairs});
  return {supported:failed.length===0, requirements, failed, nativePairs};
}
