function f = bb_results_file(name)
%BB_RESULTS_FILE  Full path of the file results/<name>.mat in the root folder of the code
%   (the folder is created if needed). The experiments save their tables there.
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
d = fullfile(root, 'results');
if ~exist(d, 'dir'), mkdir(d); end
f = fullfile(d, [name '.mat']);
end
