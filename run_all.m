function run_all(names)
%RUN_ALL  Run the checks and the experiments of the paper, in order, and save the printed
%   output in results/run_all_<date>.txt.
%
%   RUN_ALL                 everything (several hours on a laptop: see README.md)
%   RUN_ALL({'ex02_elliptic_2d', 'ex03_boundary_data'})    only the scripts listed
%
%   The timings in the paper were obtained with 8 threads: maxNumCompThreads(8) before
%   calling RUN_ALL. Each script can also be run on its own; the parameters are at the top
%   of each script.
if nargin < 1
    names = {'check01_solvers', 'check02_exact_elliptic', 'check03_exact_heat', ...
        'ex01_model_problem', 'ex02_elliptic_2d', 'ex03_boundary_data', 'ex04_pps_benchmark', ...
        'ex05_heat_2d', 'ex06_elliptic_3d', 'ex07_heat_3d', 'ex08_heating_plate', ...
        'ex09_heating_cube', 'ex10_limits'};
end
root = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(root, 'src')));
addpath(fullfile(root, 'experiments')); addpath(fullfile(root, 'checks'));
logfile = strrep(bb_results_file(['run_all_' datestr(now, 'yyyymmdd_HHMMSS')]), '.mat', '.txt');
diary(logfile);
fprintf('run_all started %s, MATLAB %s, %d threads\n', datestr(now), version, maxNumCompThreads);
for k = 1:numel(names)
    t = tic;
    run_isolated(names{k});
    fprintf('\n[%s finished in %.1f s]\n', names{k}, toc(t));
    close all;
end
fprintf('\nrun_all finished %s; output saved in %s\n', datestr(now), logfile);
diary off;
end

function run_isolated(name)
% run a script in its own workspace (the scripts start with "clear")
run(name);
end
