-- LaTeX output includes the vector master figures/<name>.pdf where the Markdown
-- edition shows figures/<name>.png.
function Image(el)
  if FORMAT:match("latex") then
    el.src = el.src:gsub("%.png$", ".pdf")
  end
  return el
end
