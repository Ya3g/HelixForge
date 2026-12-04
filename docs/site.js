"use strict";

const video = document.querySelector("#recording");
const fallback = document.querySelector("#video-fallback");
const openVideo = document.querySelector("#open-video");
const source = video.getAttribute("src");

if (source) {
  const showVideo = () => {
    video.hidden = false;
    fallback.hidden = true;
    openVideo.href = source;
    openVideo.hidden = false;
  };
  const showVideoError = () => {
    video.hidden = true;
    fallback.hidden = false;
    openVideo.hidden = true;
    document.querySelector("#recording-status").textContent = "Recording unavailable";
  };
  video.addEventListener("loadedmetadata", showVideo);
  video.addEventListener("error", showVideoError);
  if (video.error) showVideoError();
  else if (video.readyState >= HTMLMediaElement.HAVE_METADATA) showVideo();
}

const sections = [...document.querySelectorAll(".site-header nav a")];
function updateNavigation() {
  for (const link of sections) {
    if (link.hash === location.hash) {
      link.setAttribute("aria-current", "location");
    } else {
      link.removeAttribute("aria-current");
    }
  }
}

window.addEventListener("hashchange", updateNavigation);
updateNavigation();
