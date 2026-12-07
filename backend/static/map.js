(function () {
  const DEFAULT_CENTER = [12.9716, 77.5946]; // Fallback map view until GPS is granted
  const map = L.map("map").setView(DEFAULT_CENTER, 15);

  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 19,
    attribution: "&copy; OpenStreetMap contributors",
  }).addTo(map);

  const hazardLayer = L.layerGroup().addTo(map);
  let userMarker = null;
  let searchCircle = null;
  let currentUserLocation = null;

  const statusBox = document.getElementById("status-box");
  const hazardListEl = document.getElementById("hazard-list");
  const hazardCountEl = document.getElementById("hazard-count");
  const radiusSelect = document.getElementById("radius-select");
  const locateBtn = document.getElementById("locate-btn");
  const refreshBtn = document.getElementById("refresh-btn");

  const CATEGORY_COLORS = {
    open_manhole: "#ef4444",
    broken_sidewalk: "#f97316",
    construction_barrier: "#f59e0b",
    parked_two_wheeler: "#a855f7",
    parked_motorcycle_scooter: "#a855f7",
    roadside_obstacle: "#0ea5e9",
    pedestrian_path_obstacle: "#0ea5e9",
    other_obstacle: "#0ea5e9",
  };

  function setStatus(message) {
    statusBox.textContent = message;
  }

  function formatLabel(type) {
    return String(type || "obstacle").replace(/_/g, " ");
  }

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function getMarkerColor(hazardType) {
    return CATEGORY_COLORS[hazardType] || "#0ea5e9";
  }

  function updateUserPositionOnMap(lat, lon, radiusValue) {
    if (userMarker) {
      map.removeLayer(userMarker);
    }
    if (searchCircle) {
      map.removeLayer(searchCircle);
    }

    userMarker = L.circleMarker([lat, lon], {
      radius: 9,
      color: "#ffffff",
      weight: 3,
      fillColor: "#2563eb",
      fillOpacity: 1,
    })
      .addTo(map)
      .bindPopup("<strong>Your Current GPS Location</strong>");

    if (radiusValue !== "all") {
      const meters = Number(radiusValue);
      searchCircle = L.circle([lat, lon], {
        radius: meters,
        color: "#38bdf8",
        weight: 2,
        fillColor: "#38bdf8",
        fillOpacity: 0.08,
      }).addTo(map);
    }
  }

  function renderHazards(hazards) {
    hazardLayer.clearLayers();
    hazardListEl.innerHTML = "";
    hazardCountEl.textContent = String(hazards.length);

    if (hazards.length === 0) {
      const empty = document.createElement("li");
      empty.className = "hazard-item";
      empty.textContent = "No active hazards found for the selected view.";
      hazardListEl.appendChild(empty);
      return;
    }

    hazards.forEach((h) => {
      const color = getMarkerColor(h.hazard_type);
      const confPct = Math.round(Number(h.confidence || 0) * 100);
      const when = h.reported_at ? new Date(h.reported_at).toLocaleString() : "Unknown time";
      const distText =
        typeof h.distance_meters === "number" ? ` (${Math.round(h.distance_meters)} m away)` : "";

      const marker = L.circleMarker([h.latitude, h.longitude], {
        radius: 10,
        color: "#ffffff",
        weight: 2,
        fillColor: color,
        fillOpacity: 0.92,
      }).addTo(hazardLayer);

      marker.bindPopup(
        `<div>
          <strong style="text-transform:capitalize;">${escapeHtml(formatLabel(h.hazard_type))}</strong><br/>
          Confidence: ${confPct}%${escapeHtml(distText)}<br/>
          Status: ${escapeHtml(h.status)}<br/>
          Description: ${escapeHtml(h.description || "None")}<br/>
          Reported: ${escapeHtml(when)}
        </div>`
      );

      const li = document.createElement("li");
      li.className = "hazard-item";

      const titleDiv = document.createElement("div");
      titleDiv.className = "hazard-item-title";
      titleDiv.textContent = `${formatLabel(h.hazard_type)}${distText}`;

      const metaDiv = document.createElement("div");
      metaDiv.className = "hazard-item-meta";
      metaDiv.textContent = `Confidence: ${confPct}% • ${when}`;

      const descDiv = document.createElement("div");
      descDiv.className = "hazard-item-meta";
      descDiv.textContent = h.description || "No description provided";

      li.appendChild(titleDiv);
      li.appendChild(metaDiv);
      li.appendChild(descDiv);
      li.addEventListener("click", () => {
        map.setView([h.latitude, h.longitude], 18);
        marker.openPopup();
      });
      hazardListEl.appendChild(li);
    });
  }

  async function fetchHazards() {
    const selectedRadius = radiusSelect.value;
    let url = "/api/hazards?status=active";

    if (currentUserLocation && selectedRadius !== "all") {
      const { lat, lon } = currentUserLocation;
      url = `/api/hazards/nearby?latitude=${encodeURIComponent(lat)}&longitude=${encodeURIComponent(
        lon
      )}&radius=${encodeURIComponent(selectedRadius)}`;
      updateUserPositionOnMap(lat, lon, selectedRadius);
    }

    setStatus("Refreshing hazard data...");
    try {
      const resp = await fetch(url);
      if (!resp.ok) {
        const errData = await resp.json().catch(() => ({}));
        throw new Error(errData.error || `HTTP ${resp.status}`);
      }
      const data = await resp.json();
      const hazards = data.hazards || [];
      renderHazards(hazards);

      if (!currentUserLocation && hazards.length > 0) {
        map.setView([hazards[0].latitude, hazards[0].longitude], 16);
      }
      setStatus(`Showing ${hazards.length} active hazard(s).`);
    } catch (err) {
      setStatus(`Failed to load hazards: ${err.message}`);
    }
  }

  function locateUser() {
    if (!navigator.geolocation) {
      setStatus("Browser geolocation is unavailable. Showing all reported hazards.");
      fetchHazards();
      return;
    }
    setStatus("Requesting current GPS coordinates...");
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        currentUserLocation = {
          lat: pos.coords.latitude,
          lon: pos.coords.longitude,
        };
        map.setView([currentUserLocation.lat, currentUserLocation.lon], 16);
        fetchHazards();
      },
      () => {
        setStatus("GPS permission denied or unavailable. Showing all reported hazards.");
        fetchHazards();
      },
      { enableHighAccuracy: true, timeout: 8000 }
    );
  }

  locateBtn.addEventListener("click", locateUser);
  refreshBtn.addEventListener("click", fetchHazards);
  radiusSelect.addEventListener("change", fetchHazards);

  locateUser();
})();
