/* Shared by the reader, Studio preview and static book exports. */
(function (root) {
  const palettes = {
    light: { bg: '#f4efe4', paper: '#fbf8f0', ink: '#18364a', muted: '#516573',
      accent: '#28696d', soft: '#dce7df', line: '#d6d3c7' },
    dark: { bg: '#142330', paper: '#1c3040', ink: '#e8e5da', muted: '#b3c2c6',
      accent: '#8dc5bf', soft: '#294547', line: '#354957' }
  };
  function config(mode, language) {
    const p = palettes[mode === 'dark' ? 'dark' : 'light'];
    const font = language === 'fa' ? 'Vazirmatn, Tahoma, Arial, sans-serif' :
      'Inter, Segoe UI, Arial, sans-serif';
    return {
      startOnLoad: false, securityLevel: 'strict', suppressErrorRendering: true,
      theme: 'base', fontFamily: font,
      htmlLabels: false, maxTextSize: 25000,
      flowchart: { htmlLabels: false, curve: 'basis', nodeSpacing: 30, rankSpacing: 42, padding: 12 },
      themeVariables: {
        darkMode: mode === 'dark', fontFamily: font, background: p.bg,
        primaryColor: p.paper, primaryBorderColor: p.accent, primaryTextColor: p.ink,
        secondaryColor: p.soft, tertiaryColor: p.paper, textColor: p.ink,
        lineColor: p.accent, edgeLabelBackground: p.bg,
        clusterBkg: p.paper, clusterBorder: p.line,
        actorBkg: p.paper, actorBorder: p.accent, actorTextColor: p.ink,
        actorLineColor: p.muted, signalColor: p.accent, signalTextColor: p.ink,
        labelBoxBkgColor: p.paper, labelBoxBorderColor: p.line, labelTextColor: p.ink,
        noteBkgColor: p.soft, noteBorderColor: p.accent, noteTextColor: p.ink
      }
    };
  }
  function decorate(svg) {
    // Keep decision diamonds and other shapes intact. Round only box nodes
    // and sequence participants, as in the site's other surfaces.
    const doc = new DOMParser().parseFromString(svg, 'image/svg+xml');
    if (doc.querySelector('parsererror')) throw Error('Invalid Mermaid SVG');
    for (const rect of doc.querySelectorAll('g.node > rect.basic, rect.actor')) {
      if (!Number(rect.getAttribute('rx'))) rect.setAttribute('rx', '10');
      if (!Number(rect.getAttribute('ry'))) rect.setAttribute('ry', '10');
    }
    return new XMLSerializer().serializeToString(doc.documentElement);
  }
  root.BookMermaidTheme = { config, decorate };
})(globalThis);
